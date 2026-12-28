# Bosonic DQME-SQ CPU acceptance

The supported single-device path uses FlagQuantum runtime evolution with
PyTorch tensors. This check ran on macOS arm64, Python 3.12.14, PyTorch
2.14.1, CPU complex128 and QuTiP 5.4.0. Reproduce from the source root
with `python -m artifacts.validation.dqme_cpu.compare_heom` after installing
QuTiP. The runtime itself has no QuTiP dependency.

The comparison uses H = X + 0.3 Z, Q = Z and the initial ground basis vector
|0⟩. Drude-Lorentz parameters are λ = 0.16, cutoff = 0.8 and temperature = 0.6
with two Matsubara terms. Both implementations omit the tail and truncate at the
same total tier. The maximum spans 101 times on [0,1] and all four matrix entries.
The acceptance threshold is 3e-10.

| Tier | Blocks | Maximum absolute difference | Maximum trace drift |
| ---: | ---: | ---: | ---: |
| 3 | 20 | 8.9465e-11 | 8.882e-16 |
| 5 | 56 | 8.9397e-11 | 4.441e-16 |
| 7 | 120 | 8.9516e-11 | 6.661e-16 |

This comparison checks the discretized forward solution. The unit suite also
checks the analytic dephasing gradient, numerical derivatives of bath and
Hamiltonian parameters, mixed dimensions, batching and memory refusals.
No speed, accelerator, or distributed claims follow from these CPU results.
