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
    DirectedCouplingEvidence as DirectedCouplingEvidence,
)
from flagquantum.core.artifacts.compilation._v2 import (
    PhysicalInstructionEvidenceV2 as PhysicalInstructionEvidenceV2,
)
from flagquantum.core.artifacts.compilation._v3 import (
    COMPILATION_EVIDENCE_VERSION_V3 as COMPILATION_EVIDENCE_VERSION_V3,
)
from flagquantum.core.artifacts.compilation._v3 import (
    CompilationEvidenceBundleV3 as CompilationEvidenceBundleV3,
)
from flagquantum.core.artifacts.compilation._v3 import (
    MappingTransitionEvidenceV3 as MappingTransitionEvidenceV3,
)
from flagquantum.core.artifacts.compilation._v3 import (
    PhysicalPlanEvidenceV3 as PhysicalPlanEvidenceV3,
)
from flagquantum.core.artifacts.compilation._v3 import (
    _layout as _layout,
)
from flagquantum.core.artifacts.compilation._v3 import (
    _layout_from_occupancy as _layout_from_occupancy,
)
from flagquantum.core.artifacts.compilation._v3 import (
    _occupancy as _occupancy,
)
