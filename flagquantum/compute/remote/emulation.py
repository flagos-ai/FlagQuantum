"""Compatibility imports for Runtime local target emulation."""

from flagquantum.compiler.lowering.native_gate_legalization import (
    GateDecompositionRecord as GateDecompositionRecord,
)
from flagquantum.ecosystem.extensions._target_emulation import (
    emulate_declared_target as emulate_declared_target,
)
from flagquantum.runtime.target_emulation import (
    EMULATED_TARGET_ADAPTER_VERSION as EMULATED_TARGET_ADAPTER_VERSION,
)
from flagquantum.runtime.target_emulation import (
    EMULATED_TARGET_CLASS as EMULATED_TARGET_CLASS,
)
from flagquantum.runtime.target_emulation import (
    EMULATED_TARGET_DECLARATION_SOURCE_KIND as EMULATED_TARGET_DECLARATION_SOURCE_KIND,
)
from flagquantum.runtime.target_emulation import (
    EMULATED_TARGET_PROVIDER as EMULATED_TARGET_PROVIDER,
)
from flagquantum.runtime.target_emulation import (
    LOCAL_TARGET_EMULATION_SCHEMA as LOCAL_TARGET_EMULATION_SCHEMA,
)
from flagquantum.runtime.target_emulation import (
    NOISE_SOURCE_CALLER_MODEL as NOISE_SOURCE_CALLER_MODEL,
)
from flagquantum.runtime.target_emulation import (
    NOISE_SOURCE_DEVICE_PROFILE as NOISE_SOURCE_DEVICE_PROFILE,
)
from flagquantum.runtime.target_emulation import (
    NOISE_SOURCE_NONE as NOISE_SOURCE_NONE,
)
from flagquantum.runtime.target_emulation import (
    EmulatedExecutionRecord as EmulatedExecutionRecord,
)
from flagquantum.runtime.target_emulation import (
    LocalTargetEmulation as LocalTargetEmulation,
)
from flagquantum.runtime.target_emulation import (
    TargetCompilationDiagnostic as TargetCompilationDiagnostic,
)
from flagquantum.runtime.target_emulation import (
    TargetEmulationError as TargetEmulationError,
)
from flagquantum.runtime.target_emulation import (
    __all__ as _RUNTIME_EMULATION_EXPORTS,
)
from flagquantum.runtime.target_emulation import (
    emulate as emulate,
)

__all__ = (*_RUNTIME_EMULATION_EXPORTS, "emulate_declared_target")
