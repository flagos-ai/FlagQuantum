"""Historical registry and frontend registration imports."""

from collections.abc import Mapping as Mapping
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace
from types import MappingProxyType as MappingProxyType

from flagquantum.compiler.construction.operator_registration import (
    register_operator as register_operator,
)
from flagquantum.core.operators.registry import OperatorRegistry as OperatorRegistry

from ..core.operator_schema import ADJOINT_RULES as ADJOINT_RULES
from ..core.operator_schema import OPERATOR_ALIASES as OPERATOR_ALIASES
from ..core.operator_schema import OPERATOR_SCHEMAS as OPERATOR_SCHEMAS
from ..core.operator_schema import OperatorSchema as OperatorSchema

# Keep the historical namespace available to get_type_hints and serializers.


__all__ = ["OperatorRegistry", "register_operator"]


# Resolve published class annotations in this public module without owner side effects.
