"""Strict JSON decoding and compilation evidence version dispatch."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ._shared import (
    _MAX_BUNDLE_BYTES,
    COMPILATION_EVIDENCE_VERSION,
)
from ._v1 import (
    CompilationEvidenceBundle,
)

if TYPE_CHECKING:
    from ._v2 import CompilationEvidenceBundleV2
    from ._v3 import CompilationEvidenceBundleV3
    from ._v4 import CompilationEvidenceBundleV4
    from ._v5 import CompilationEvidenceBundleV5


def read_compilation_evidence_bundle_json(
    payload: str,
) -> (
    CompilationEvidenceBundle
    | CompilationEvidenceBundleV2
    | CompilationEvidenceBundleV3
    | CompilationEvidenceBundleV4
    | CompilationEvidenceBundleV5
):
    """Decode a bundle while rejecting duplicate JSON keys at every depth."""

    if type(payload) is not str:
        raise TypeError("compilation evidence JSON must be a string")
    if len(payload.encode("utf-8")) > _MAX_BUNDLE_BYTES:
        raise ValueError("compilation evidence exceeds maximum UTF-8 bytes")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate compilation evidence field {key!r}")
            result[key] = value
        return result

    try:
        decoded = json.loads(payload, object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError as error:
        raise ValueError("compilation evidence must be valid JSON") from error
    if not isinstance(decoded, Mapping):
        raise TypeError("compilation evidence bundle must be a mapping")
    version = decoded.get("version")
    if version == COMPILATION_EVIDENCE_VERSION:
        return CompilationEvidenceBundle.from_dict(decoded)
    if version == "2.0":
        from ._v2 import CompilationEvidenceBundleV2

        return CompilationEvidenceBundleV2.from_dict(decoded)
    if version == "3.0":
        from ._v3 import CompilationEvidenceBundleV3

        return CompilationEvidenceBundleV3.from_dict(decoded)
    if version == "4.0":
        from ._v4 import CompilationEvidenceBundleV4

        return CompilationEvidenceBundleV4.from_dict(decoded)
    if version == "5.0":
        from ._v5 import CompilationEvidenceBundleV5

        return CompilationEvidenceBundleV5.from_dict(decoded)
    raise ValueError(f"unsupported compilation evidence version {version!r}")


read_compilation_evidence_bundle_json.__module__ = (
    "flagquantum.core._compilation_evidence"
)
