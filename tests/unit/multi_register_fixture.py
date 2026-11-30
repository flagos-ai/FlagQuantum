"""Compatibility imports for the authoritative Compiler register graph."""

from tests._reference_dependencies import unavailable_reference

try:
    from flagquantum.compiler.registers.layout.shaped_demonstration import (
        companion_signatures as companion_signatures,
    )
    from flagquantum.compiler.registers.layout.shaped_demonstration import (
        multi_register_fixture as multi_register_fixture,
    )
except ModuleNotFoundError as error:
    unavailable_reference(error)
