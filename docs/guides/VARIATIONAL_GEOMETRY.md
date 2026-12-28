# Optimize a variational total energy

Run at the repository root with Torch. The H2 example uses the native
STO-3G solver and needs no external chemistry package.

```python
from math import dist
from examples.algorithms.h2_geometry_vqe import solve
from flagquantum.algorithms.chemistry.molecular.geometry import optimize_geometry
from flagquantum.algorithms.chemistry.molecular.integrals import MolecularGeometry

start = MolecularGeometry.from_bohr([("H", (0, 0, 0)), ("H", (0, 0, 1.6))])
result = optimize_geometry(start, lambda geometry: solve(geometry)[1], max_steps=10)
assert result.reason == "gradient_tolerance"
assert abs(dist(*result.geometry.coordinates) - 0.734866) < 1e-4
print(result.energies, result.gradient, result.evaluations)
```

At each displaced geometry the callback rebuilds the Hamiltonian and optimizes
the electronic state. Total energies include nuclear repulsion once. The run
above took 78 electronic solves and lowered the energy from about -1.128816
to -1.137306 Ha. Stored coordinates use angstroms. The numerical gradient uses
Ha/Bohr and the opposite sign from a force.

For other geometries provide a deterministic total-energy solver appropriate
to the molecule and electronic sector. The example pair ansatz is H2-specific.
Central differences require six solves per atom per gradient. Check the result
at a smaller step and tighter electronic convergence before relying on it.
A noisy or insufficiently converged energy can spoil the quotient.
Inspect `reason` for `line_search_failed` or `max_steps` before claiming
stationarity. A small gradient alone does not establish a global minimum.
