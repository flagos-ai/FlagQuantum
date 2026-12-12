"""Compatibility imports for Torch time-integration numerics."""

from ..torch.integrators.crank_nicolson import (
    _crank_nicolson_interval as _crank_nicolson_interval,
)
from ..torch.integrators.crank_nicolson import (
    _crank_nicolson_step as _crank_nicolson_step,
)
