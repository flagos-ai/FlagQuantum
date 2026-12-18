"""Shared array types for detector records, probabilities and weights."""

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

_Bits: TypeAlias = NDArray[np.uint8]
_Floats: TypeAlias = NDArray[np.float64]
