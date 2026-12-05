"""Public circuit IR exports with stable schema and object identities."""

from flagquantum.core.ir.circuit import (
    IR_VERSION as IR_VERSION,
)
from flagquantum.core.ir.circuit import (
    OPCODE_SCHEMAS as OPCODE_SCHEMAS,
)
from flagquantum.core.ir.circuit import (
    CircuitIR as CircuitIR,
)
from flagquantum.core.ir.circuit import (
    Instruction as Instruction,
)
from flagquantum.core.ir.circuit import (
    IRSerializationError as IRSerializationError,
)
from flagquantum.core.ir.circuit import (
    IRValidationError as IRValidationError,
)
from flagquantum.core.ir.circuit import (
    MeasurementNode as MeasurementNode,
)
from flagquantum.core.ir.circuit import (
    ObservableNode as ObservableNode,
)
from flagquantum.core.ir.circuit import (
    OpcodeSchema as OpcodeSchema,
)
from flagquantum.core.ir.circuit import (
    ensure_circuit_ir as ensure_circuit_ir,
)
from flagquantum.core.ir.circuit import (
    from_engine_qir as from_engine_qir,
)

__all__ = [
    "IR_VERSION",
    "IRSerializationError",
    "IRValidationError",
    "OpcodeSchema",
    "OPCODE_SCHEMAS",
    "Instruction",
    "ObservableNode",
    "MeasurementNode",
    "CircuitIR",
    "ensure_circuit_ir",
    "from_engine_qir",
]
