"""Shared artifact codec rules and limits."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType
from typing import Any

ARTIFACT_ENVELOPE_VERSION = "1.0"


PROGRAM_ARTIFACT_V2_VERSION = "2.0"


PROGRAM_ARTIFACT_V3_VERSION = "3.0"


_SHA256 = re.compile(r"[0-9a-f]{64}")


_V2_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024


_V2_MAX_ENVELOPE_BYTES = 18 * 1024 * 1024


_V2_MAX_DEPTH = 8


_V2_MAX_ENTRIES = 4096


_V2_MAX_CIRCUIT_PAYLOAD_ENTRIES = 65_536


_V2_MAX_STRING_BYTES = 4096


_V2_FIELDS = {
    "schema",
    "version",
    "kind",
    "producer",
    "profile",
    "payload",
    "payload_sha256",
    "circuit_content_hash",
    "requirements",
    "target",
    "compilation",
    "parameter_schema",
    "result_schema",
    "artifact_identity",
}


_V2_PROFILES = {
    "circuit-ir-1.0": {
        "name": "circuit-ir-1.0",
        "media_type": "application/vnd.flagquantum.circuit-ir+json;version=1.0",
        "encoding": "canonical-json",
    },
    "openqasm-2.0": {
        "name": "openqasm-2.0",
        "media_type": "text/x-openqasm;version=2.0;charset=utf-8",
        "encoding": "utf-8",
    },
    "openqasm-3.0": {
        "name": "openqasm-3.0",
        "media_type": "text/x-openqasm;version=3.0;charset=utf-8",
        "encoding": "utf-8",
    },
    "qcis-1.0": {
        "name": "qcis-1.0",
        "media_type": "text/x-qcis;version=1.0;charset=utf-8",
        "encoding": "utf-8",
    },
}


_V2_SENSITIVE_KEY_FRAGMENTS = (
    "account",
    "callback",
    "credential",
    "handle",
    "job_id",
    "path",
    "private_key",
    "queue",
    "secret",
    "tenant",
    "token",
    "url",
)

_V2_SENSITIVE_KEY = re.compile("|".join(map(re.escape, _V2_SENSITIVE_KEY_FRAGMENTS)))


class ArtifactKind(str, Enum):
    SOURCE = "source"
    CIRCUIT = "circuit"
    LOGICAL = "logical"
    PHYSICAL = "physical"
    PULSE = "pulse"
    NETWORK = "network"
    SIMULATION_PLAN = "simulation_plan"
    EXECUTABLE = "executable"


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_value(to_dict())
    raise TypeError(f"artifact value {type(value).__name__} is not serializable")


def _freeze(value: Any) -> Any:
    normalized = _json_value(value)
    if isinstance(normalized, Mapping):
        return MappingProxyType(
            {key: _freeze(item) for key, item in normalized.items()}
        )
    if isinstance(normalized, list):
        return tuple(_freeze(item) for item in normalized)
    return normalized


def _within_json_encoding_budget(value: Any, maximum_bytes: int) -> bool:
    """Use a conservative bound for single-buffer encoding of plain JSON trees."""
    # Work through iterators so even a large list does not allocate a second
    # stack entry per element. Non-plain objects use the standard encoder.
    stack = [iter((value,))]
    while stack:
        for item in stack[-1]:
            kind = type(item)
            if kind is dict:
                maximum_bytes -= 2 + 2 * len(item)
                if maximum_bytes < 0 or len(stack) >= 16:
                    return False
                stack.append(iter(item.values()))
                stack.append(iter(item))
                break
            if kind is list or kind is tuple:
                maximum_bytes -= 2 + len(item)
                if maximum_bytes < 0 or len(stack) >= 16:
                    return False
                stack.append(iter(item))
                break
            if kind is str:
                # ensure_ascii emits at most two six-byte surrogate escapes
                # per character, or one six-byte escape for ASCII controls.
                maximum_bytes -= 2 + len(item) * (6 if item.isascii() else 12)
            elif kind is int:
                maximum_bytes -= 2 + item.bit_length()
            elif kind is float:
                maximum_bytes -= 32
            elif item is None or kind is bool:
                maximum_bytes -= 5
            else:
                return False
            if maximum_bytes < 0:
                return False
        else:
            stack.pop()
    return True


def _canonical_json_bytes(value: Any, *, maximum_bytes: int | None = None) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    if maximum_bytes is None or _within_json_encoding_budget(value, maximum_bytes):
        return encoder.encode(value).encode("utf-8")
    encoded = bytearray()
    for chunk in encoder.iterencode(value):
        part = chunk.encode("utf-8")
        if len(encoded) + len(part) > maximum_bytes:
            raise ValueError("artifact payload exceeds maximum UTF-8 bytes")
        encoded.extend(part)
    return bytes(encoded)


def _strict_v2_value(
    value: Any,
    *,
    owner: str,
    depth: int = 0,
    counter: list[int] | None = None,
    limit_strings: bool = True,
    maximum_entries: int = _V2_MAX_ENTRIES,
    freeze: bool = True,
) -> Any:
    kind = type(value)
    if value is None or kind is bool or kind is int:
        return value
    if kind is str:
        # A JSON token cannot be shorter than its source string. Bound the
        # encoder's largest token before it allocates an escaped copy.
        if not limit_strings and len(value) > _V2_MAX_PAYLOAD_BYTES:
            raise ValueError("artifact payload exceeds maximum UTF-8 bytes")
        if limit_strings and len(value.encode("utf-8")) > _V2_MAX_STRING_BYTES:
            raise ValueError(
                f"{owner} string exceeds maximum UTF-8 bytes {_V2_MAX_STRING_BYTES}"
            )
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError(f"{owner} cannot contain non-finite numbers")
        return value

    mapping = kind is dict or (
        kind is not tuple and kind is not list and isinstance(value, Mapping)
    )
    if mapping or isinstance(value, (tuple, list)):
        if depth > _V2_MAX_DEPTH:
            raise ValueError(f"{owner} exceeds maximum nesting depth {_V2_MAX_DEPTH}")
        if counter is None:
            counter = [0]
        counter[0] += len(value)
        if counter[0] > maximum_entries:
            raise ValueError(f"{owner} exceeds maximum entry count {maximum_entries}")
        if not mapping:
            items = (
                _strict_v2_value(
                    item,
                    owner=owner,
                    depth=depth + 1,
                    counter=counter,
                    limit_strings=limit_strings,
                    maximum_entries=maximum_entries,
                    freeze=freeze,
                )
                for item in value
            )
            if freeze:
                return tuple(items)
            for _ in items:
                pass
            return None
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise TypeError(f"{owner} keys must be non-empty strings")
            if not limit_strings and len(key) > _V2_MAX_PAYLOAD_BYTES:
                raise ValueError("artifact payload exceeds maximum UTF-8 bytes")
            validated = _strict_v2_value(
                item,
                owner=owner,
                depth=depth + 1,
                counter=counter,
                limit_strings=limit_strings,
                maximum_entries=maximum_entries,
                freeze=freeze,
            )
            if freeze:
                normalized[key] = validated
        return MappingProxyType(normalized) if freeze else None
    raise TypeError(f"{owner} contains unsupported value type {type(value).__name__}")


def _strict_fields(
    value: Any,
    *,
    expected: set[str],
    owner: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{owner} must be a mapping")
    unknown = set(value) - expected
    missing = expected - set(value)
    if unknown:
        raise ValueError(f"unknown {owner} field(s): " + ", ".join(sorted(unknown)))
    if missing:
        raise ValueError(f"missing {owner} field(s): " + ", ".join(sorted(missing)))
    return dict(value)


def _thaw_v2(value: Any) -> Any:
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if isinstance(value, Mapping):
        return {key: _thaw_v2(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_v2(item) for item in value]
    return value


def _require_sha256(value: Any, *, owner: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{owner} must be a lowercase SHA-256 hex digest")
    return value


def _reject_sensitive_v2(value: Any, *, owner: str) -> None:
    kind = type(value)
    if kind is dict or (kind is not str and isinstance(value, Mapping)):
        for key, item in value.items():
            if _V2_SENSITIVE_KEY.search(key.lower().replace("-", "_")):
                raise ValueError(f"{owner} contains prohibited field {key!r}")
            _reject_sensitive_v2(item, owner=owner)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _reject_sensitive_v2(item, owner=owner)
    elif isinstance(value, str) and value.startswith(
        ("/", "~/", "file://", "http://", "https://")
    ):
        raise ValueError(f"{owner} contains a prohibited locator")


def _profile(value: Any) -> Mapping[str, Any]:
    profile = _strict_fields(
        value,
        expected={"name", "media_type", "encoding"},
        owner="artifact profile",
    )
    if any(type(profile[key]) is not str for key in profile):
        raise TypeError("artifact profile values must be strings")
    expected = _V2_PROFILES.get(profile["name"])
    if expected is None or profile != expected:
        raise ValueError("unsupported or inconsistent artifact profile")
    return MappingProxyType(profile)


def _parameter_names(circuit_ir: Any) -> tuple[str, ...]:
    from flagquantum.core.parameters import parameter_names_in_value

    names: set[str] = set()
    for instruction in circuit_ir.instructions:
        names.update(parameter_names_in_value(instruction.params))
        names.update(parameter_names_in_value(instruction.matrix))
    for observable in circuit_ir.observables:
        names.update(parameter_names_in_value(observable.coefficient))
    return tuple(sorted(names))


ArtifactKind.__module__ = "flagquantum.core._artifacts"
