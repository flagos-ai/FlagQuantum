"""Published density-matrix entry points backed by Torch numerics."""

from flagquantum.simulation.kernels.catalog import KERNEL_DEVICES as KERNEL_DEVICES

from .torch.evolution import (
    apply_kraus_density as apply_kraus_density,
)
from .torch.evolution import (
    apply_unitary_density as apply_unitary_density,
)
from .torch.evolution import (
    density_matrix as density_matrix,
)
from .torch.evolution import (
    density_matrix_from_ir as density_matrix_from_ir,
)
from .torch.evolution import (
    expand_operator as expand_operator,
)
from .torch.evolution import (
    expectation_z_density as expectation_z_density,
)
from .torch.evolution import (
    reduced_density_matrix as reduced_density_matrix,
)
from .torch.measurement import (
    _DensityMatrixTarget as _DensityMatrixTarget,
)
from .torch.measurement import (
    _draw_probability_indices as _draw_probability_indices,
)
from .torch.measurement import (
    _instrument_probabilities as _instrument_probabilities,
)

__all__ = (
    "apply_kraus_density",
    "apply_unitary_density",
    "density_matrix",
    "density_matrix_from_ir",
    "expectation_z_density",
    "expand_operator",
    "reduced_density_matrix",
)
