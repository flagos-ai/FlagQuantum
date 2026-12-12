"""Compatibility imports for compilation evidence records."""

from collections.abc import Mapping as Mapping
from typing import Any as Any

from flagquantum.core.artifacts.compilation._shared import (
    CouplingEvidence as CouplingEvidence,
)
from flagquantum.core.artifacts.compilation._shared import (
    MappingTransitionEvidence as MappingTransitionEvidence,
)
from flagquantum.core.artifacts.compilation._v2 import (
    COMPILATION_EVIDENCE_VERSION_V2 as COMPILATION_EVIDENCE_VERSION_V2,
)
from flagquantum.core.artifacts.compilation._v2 import (
    CompilationEvidenceBundleV2 as CompilationEvidenceBundleV2,
)
from flagquantum.core.artifacts.compilation._v2 import (
    DirectedCouplingEvidence as DirectedCouplingEvidence,
)
from flagquantum.core.artifacts.compilation._v2 import (
    PhysicalInstructionEvidenceV2 as PhysicalInstructionEvidenceV2,
)
from flagquantum.core.artifacts.compilation._v2 import (
    PhysicalPlanEvidenceV2 as PhysicalPlanEvidenceV2,
)
from flagquantum.core.artifacts.compilation._v2 import (
    _critical_path as _critical_path,
)
from flagquantum.core.artifacts.compilation._v2 import (
    _validate_direction_groups as _validate_direction_groups,
)
