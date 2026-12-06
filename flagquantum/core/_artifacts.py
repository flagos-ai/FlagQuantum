"""Compatibility imports for the relocated Core contract implementations."""

from collections.abc import Mapping as Mapping
from typing import Any as Any

from flagquantum.core.artifacts.program._shared import (
    _SHA256 as _SHA256,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_FIELDS as _V2_FIELDS,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_CIRCUIT_PAYLOAD_ENTRIES as _V2_MAX_CIRCUIT_PAYLOAD_ENTRIES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_DEPTH as _V2_MAX_DEPTH,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_ENTRIES as _V2_MAX_ENTRIES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_ENVELOPE_BYTES as _V2_MAX_ENVELOPE_BYTES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_PAYLOAD_BYTES as _V2_MAX_PAYLOAD_BYTES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_MAX_STRING_BYTES as _V2_MAX_STRING_BYTES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_PROFILES as _V2_PROFILES,
)
from flagquantum.core.artifacts.program._shared import (
    _V2_SENSITIVE_KEY_FRAGMENTS as _V2_SENSITIVE_KEY_FRAGMENTS,
)
from flagquantum.core.artifacts.program._shared import (
    ARTIFACT_ENVELOPE_VERSION as ARTIFACT_ENVELOPE_VERSION,
)
from flagquantum.core.artifacts.program._shared import (
    PROGRAM_ARTIFACT_V2_VERSION as PROGRAM_ARTIFACT_V2_VERSION,
)
from flagquantum.core.artifacts.program._shared import (
    PROGRAM_ARTIFACT_V3_VERSION as PROGRAM_ARTIFACT_V3_VERSION,
)
from flagquantum.core.artifacts.program._shared import (
    ArtifactKind as ArtifactKind,
)
from flagquantum.core.artifacts.program._shared import (
    _canonical_json_bytes as _canonical_json_bytes,
)
from flagquantum.core.artifacts.program._shared import (
    _freeze as _freeze,
)
from flagquantum.core.artifacts.program._shared import (
    _json_value as _json_value,
)
from flagquantum.core.artifacts.program._shared import (
    _parameter_names as _parameter_names,
)
from flagquantum.core.artifacts.program._shared import (
    _profile as _profile,
)
from flagquantum.core.artifacts.program._shared import (
    _reject_sensitive_v2 as _reject_sensitive_v2,
)
from flagquantum.core.artifacts.program._shared import (
    _require_sha256 as _require_sha256,
)
from flagquantum.core.artifacts.program._shared import (
    _strict_fields as _strict_fields,
)
from flagquantum.core.artifacts.program._shared import (
    _strict_v2_value as _strict_v2_value,
)
from flagquantum.core.artifacts.program._shared import (
    _thaw_v2 as _thaw_v2,
)
from flagquantum.core.artifacts.program.binding import (
    CircuitArtifactBindingResult as CircuitArtifactBindingResult,
)
from flagquantum.core.artifacts.program.binding import (
    _circuit_artifact_binding_identity as _circuit_artifact_binding_identity,
)
from flagquantum.core.artifacts.program.binding import (
    bind_circuit_artifact as bind_circuit_artifact,
)
from flagquantum.core.artifacts.program.reader import (
    migrate_v1_circuit_artifact as migrate_v1_circuit_artifact,
)
from flagquantum.core.artifacts.program.reader import (
    read_program_artifact as read_program_artifact,
)
from flagquantum.core.artifacts.program.reader import (
    read_program_artifact_json as read_program_artifact_json,
)
from flagquantum.core.artifacts.program.v1 import (
    ProgramArtifact as ProgramArtifact,
)
from flagquantum.core.artifacts.program.v2 import (
    ProgramArtifactV2 as ProgramArtifactV2,
)
from flagquantum.core.artifacts.program.v3 import (
    ProgramArtifactV3 as ProgramArtifactV3,
)

__all__ = (
    "ARTIFACT_ENVELOPE_VERSION",
    "PROGRAM_ARTIFACT_V2_VERSION",
    "PROGRAM_ARTIFACT_V3_VERSION",
    "ArtifactKind",
    "CircuitArtifactBindingResult",
    "ProgramArtifact",
    "ProgramArtifactV2",
    "ProgramArtifactV3",
    "bind_circuit_artifact",
    "migrate_v1_circuit_artifact",
    "read_program_artifact",
    "read_program_artifact_json",
)
