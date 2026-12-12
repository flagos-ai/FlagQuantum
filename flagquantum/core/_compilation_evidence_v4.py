"""Compatibility imports for compilation evidence records."""

from collections.abc import Mapping as Mapping
from typing import Any as Any

from flagquantum.core.artifacts.compilation._shared import (
    CouplingEvidence as CouplingEvidence,
)
from flagquantum.core.artifacts.compilation._shared import (
    MappingTransitionEvidence as MappingTransitionEvidence,
)
from flagquantum.core.artifacts.compilation._v4 import (
    BlockRewriteEvidence as BlockRewriteEvidence,
)
from flagquantum.core.artifacts.compilation._v4 import (
    CompilationEvidenceBundleV4 as CompilationEvidenceBundleV4,
)
from flagquantum.core.artifacts.compilation._v4 import (
    NativeInputInstructionEvidence as NativeInputInstructionEvidence,
)
from flagquantum.core.artifacts.compilation._v4 import (
    PhysicalInstructionEvidenceV4 as PhysicalInstructionEvidenceV4,
)
from flagquantum.core.artifacts.compilation._v4 import (
    PhysicalPlanEvidenceV4 as PhysicalPlanEvidenceV4,
)
from flagquantum.core.artifacts.compilation._v4 import (
    _array as _array,
)
from flagquantum.core.artifacts.compilation._v4 import (
    _indices as _indices,
)
from flagquantum.core.artifacts.compilation._v4 import (
    _opcode as _opcode,
)
from flagquantum.core.artifacts.compilation._v4 import (
    _qubits as _qubits,
)
