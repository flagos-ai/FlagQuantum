#  Copyright 2025 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

# Adapted from Qualtran v0.7.0 rotation_synthesis/protocols/__init__.py.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/rotation_synthesis/protocols/__init__.py

"""Internal rotation synthesis approximation protocols."""

from flagquantum.compiler.synthesis.rotations._rotation_protocols._clifford_t_synthesis import (
    diagonal_unitary_approx,
    fallback_protocol,
    magnitude_approx,
    mixed_diagonal_protocol,
    mixed_fallback_protocol,
)
from flagquantum.compiler.synthesis.rotations._rotation_protocols._diagonal import (
    Diagonal,
)
from flagquantum.compiler.synthesis.rotations._rotation_protocols._fallback import (
    Fallback,
)
from flagquantum.compiler.synthesis.rotations._rotation_protocols._mixed_diagonal import (
    MixedDiagonal,
)
from flagquantum.compiler.synthesis.rotations._rotation_protocols._protocol import (
    ApproxProblem,
    PointCollector,
    SimplePointCollector,
    SplitRegionCollector,
)

__all__ = [
    "ApproxProblem",
    "Diagonal",
    "Fallback",
    "MixedDiagonal",
    "PointCollector",
    "SimplePointCollector",
    "SplitRegionCollector",
    "diagonal_unitary_approx",
    "fallback_protocol",
    "magnitude_approx",
    "mixed_diagonal_protocol",
    "mixed_fallback_protocol",
]
