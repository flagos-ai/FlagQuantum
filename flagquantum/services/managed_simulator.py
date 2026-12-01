"""Historical import facade for the relocated implementation."""

from flagquantum.runtime.managed_simulator import (
    ManagedSimulatorExecution as ManagedSimulatorExecution,
)
from flagquantum.runtime.managed_simulator import (
    ManagedSimulatorReceipt as ManagedSimulatorReceipt,
)
from flagquantum.runtime.managed_simulator import __all__ as __all__
from flagquantum.runtime.managed_simulator import (
    managed_quafu_simulator_device as managed_quafu_simulator_device,
)
from flagquantum.runtime.managed_simulator import (
    run_managed_quafu_simulator as run_managed_quafu_simulator,
)
from flagquantum.runtime.results import ExecutionResult as ExecutionResult
