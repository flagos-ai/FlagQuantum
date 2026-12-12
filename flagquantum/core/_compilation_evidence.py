"""Compatibility imports for the relocated Core contract implementations."""

from collections.abc import Mapping as Mapping
from typing import Any as Any

from flagquantum.core.artifacts.compilation._shared import (
    _COUPLING_FIELDS as _COUPLING_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _DEPENDENCY_KINDS as _DEPENDENCY_KINDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _INSTRUCTION_FIELDS as _INSTRUCTION_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _MAX_BUNDLE_BYTES as _MAX_BUNDLE_BYTES,
)
from flagquantum.core.artifacts.compilation._shared import (
    _MAX_PREDECESSORS as _MAX_PREDECESSORS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _MAX_RECORDS as _MAX_RECORDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _MAX_STRING_BYTES as _MAX_STRING_BYTES,
)
from flagquantum.core.artifacts.compilation._shared import (
    _ORIGINS as _ORIGINS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _OUTPUT_FIELDS as _OUTPUT_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _PLAN_FIELDS as _PLAN_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _ROUTING_PHASES as _ROUTING_PHASES,
)
from flagquantum.core.artifacts.compilation._shared import (
    _SCHEMA as _SCHEMA,
)
from flagquantum.core.artifacts.compilation._shared import (
    _SHA256 as _SHA256,
)
from flagquantum.core.artifacts.compilation._shared import (
    _SOURCE_FIELDS as _SOURCE_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _TARGET_FIELDS as _TARGET_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _TOP_LEVEL_FIELDS as _TOP_LEVEL_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    _TRANSITION_FIELDS as _TRANSITION_FIELDS,
)
from flagquantum.core.artifacts.compilation._shared import (
    COMPILATION_EVIDENCE_VERSION as COMPILATION_EVIDENCE_VERSION,
)
from flagquantum.core.artifacts.compilation._shared import (
    CouplingEvidence as CouplingEvidence,
)
from flagquantum.core.artifacts.compilation._shared import (
    MappingTransitionEvidence as MappingTransitionEvidence,
)
from flagquantum.core.artifacts.compilation._shared import (
    _bounded_string as _bounded_string,
)
from flagquantum.core.artifacts.compilation._shared import (
    _canonical_bytes as _canonical_bytes,
)
from flagquantum.core.artifacts.compilation._shared import (
    _closed as _closed,
)
from flagquantum.core.artifacts.compilation._shared import (
    _coupling_identity as _coupling_identity,
)
from flagquantum.core.artifacts.compilation._shared import (
    _index as _index,
)
from flagquantum.core.artifacts.compilation._shared import (
    _int_tuple as _int_tuple,
)
from flagquantum.core.artifacts.compilation._shared import (
    _sha256 as _sha256,
)
from flagquantum.core.artifacts.compilation._shared import (
    _swap_layout as _swap_layout,
)
from flagquantum.core.artifacts.compilation._shared import (
    _wire_pair as _wire_pair,
)
from flagquantum.core.artifacts.compilation._v1 import (
    CompilationEvidenceBundle as CompilationEvidenceBundle,
)
from flagquantum.core.artifacts.compilation._v1 import (
    PhysicalInstructionEvidence as PhysicalInstructionEvidence,
)
from flagquantum.core.artifacts.compilation._v1 import (
    PhysicalPlanEvidence as PhysicalPlanEvidence,
)
from flagquantum.core.artifacts.compilation._v1 import (
    _critical_path as _critical_path,
)
from flagquantum.core.artifacts.compilation.reader import (
    read_compilation_evidence_bundle_json as read_compilation_evidence_bundle_json,
)

__all__ = (
    "COMPILATION_EVIDENCE_VERSION",
    "CompilationEvidenceBundle",
    "CouplingEvidence",
    "MappingTransitionEvidence",
    "PhysicalInstructionEvidence",
    "PhysicalPlanEvidence",
    "read_compilation_evidence_bundle_json",
)
