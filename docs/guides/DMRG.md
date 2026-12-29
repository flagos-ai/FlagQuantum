# Two-site DMRG on open chains

Use the experimental single-device solver to minimize a static spin Hamiltonian.
For two spins with unit antiferromagnetic Pauli couplings the singlet energy is −3.

```python
import flagquantum as fq
from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian

h = heisenberg_chain_hamiltonian(2)
result = fq.experimental.simulation.run_dmrg(h, n_qubits=2, max_bond=4)
assert result.converged
assert abs(result.energy + 3.0) < 1e-8
print(result.energy_history, result.energy_variance)
```

A sweep visits each bond from left to right and then from right to left.
The result records the normalized energy after both passes, the largest
pre-truncation local Ritz residual and the sum of squared discarded singular
values per sweep. The energy is the Rayleigh quotient
`<psi|H|psi> / <psi|psi>`. The final variance is
`||(H - E) psi||² / <psi|psi>`. The solver never constructs the full
statevector or Hamiltonian.

The requested `dtype` controls MPS storage, truncation and the Lanczos basis.
It is reported in `result.precision`. With `torch.complex64`, the solver
accumulates the left and right environments in complex128. It removes a
scalar identity shift from the local operator before casting to complex64
for repeated contractions. This reduces cancellation on long chains.
The shift leaves eigenvectors and residual norms unchanged.

The projected eigensolve and Rayleigh quotients use double precision.
The solver checks the rounded candidate vector against the original
complex128 environments with the same scalar shift. The final energy
and variance also use complex128 on the same device. This increases
environment storage and verification cost. It cannot recover information
lost during truncation. A tolerance below the attainable precision of
the stored vector may prevent convergence.

The stopping test requires consecutive sweep energies within the absolute
`tolerance` and every local solve in the last sweep within `local_tolerance`.
Inspect `converged`, `energy_variance` and `discarded_weights` together.
A stable energy at a small bond cap may still have a large variance. An
eigenstate can also be excited. Check multiple seeds and increase `max_bond`
before interpreting a low energy as a ground-state estimate.

Use `initial_state=result.state` to continue from a private copy with the
same device and precision. The new cap must accommodate its bonds. By default
a seeded random product state is used. The first forward pass perturbs the
local Lanczos seeds to explore directions outside an invariant starting
subspace. This solver does not preserve a chosen symmetry sector.

Supported inputs are real, static Pauli sums with identity, one-site and
adjacent two-site terms on an open chain. Use CPU or one CUDA device,
`torch.complex128` or `torch.complex64`. For single precision, start with
`tolerance=1e-5` and `local_tolerance=1e-5` and check residuals against the
energy scale. Gradients, batching, arbitrary long-range interactions and
distributed execution are unsupported. The experimental API may change.

## Reproduce a reference check

From the source checkout, run the following CPU command. The optional
reference diagonalizes a separate small Hamiltonian after timing the solver.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --model heisenberg --sites 8 --bond 16 --exact --output /tmp/dmrg.json
```

For longer open Ising chains with coupling 1 and field 0.7, the free-fermion
ground energy is minus the sum of the singular values of the bidiagonal
matrix with diagonal 0.7 and upper diagonal 1. This provides an independent
check without a matrix of dimension two to the power of the chain length.

```python
import torch
import flagquantum as fq
from flagquantum.algorithms import transverse_field_ising

n = 16
h = transverse_field_ising(n, field=0.7)
result = fq.experimental.simulation.run_dmrg(h, n_qubits=n, max_bond=32)
b = 0.7 * torch.eye(n, dtype=torch.float64)
b.diagonal(1).fill_(1.0)
reference = -torch.linalg.svdvals(b).sum().item()
print(result.converged, abs(result.energy - reference))
```

## Choose a CUDA bond decomposition

The default `svd_driver="gesvd"` uses the standard SVD path. On CUDA,
`svd_driver="gram_eigh_fp64"` opts into a double-precision eigendecomposition
of the smaller Gram matrix. This can speed up large bond splits on devices
with high FP64 throughput. It can also increase temporary memory or take
longer than the default. Compare both settings on the same device.

The Gram path retains the complete spectrum for cutoff selection and
discarded weight, but forms projected factors only up to the bond cap.
Forming a Gram matrix squares the condition number. Small singular values
near the cutoff can lose accuracy, particularly for nearly rank-deficient
states. Check the retained bonds, variance and energy against the default
before adopting this option. Use the standard driver when the smallest
singular values matter.

`result.svd_driver` records the request. `result.split_counts` counts the
actual decompositions over all sweeps, including QR for untruncated splits
with zero cutoff and `gesvd` when the Gram path is ineligible or fails.
For example, the following command reports both fields alongside the
solver diagnostics and a small dense reference.

```sh
python -m benchmarks.runners.tn.benchmark_dmrg --device cuda --model heisenberg --sites 8 --bond 16 --precision complex64 --svd-driver gram_eigh_fp64 --exact --output /tmp/dmrg-gram.json
```
