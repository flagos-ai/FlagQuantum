# Bosonic DQME-SQ CPU acceptance

The supported single-device path uses FlagQuantum runtime evolution with
PyTorch tensors. This check ran on macOS arm64, Python 3.12.14, PyTorch
2.14.1 and CPU complex128. The original reference data used QuTiP 5.4.0.
Run `python -m pytest tests/integration/test_dqme_heom.py` to check the
stored tier-five samples. No external solver is needed for the tests.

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

## FlagQuantum-only circuit comparison

Run `python -m examples.simulation.dqme_circuit`. The example fixes the
initial state, generator and tier while varying the time step. All three
representations agreed at the shown precision on arm64 CPU complex128.
The reference uses the native Krylov hierarchy at the same cutoff.

| Intervals to t = 0.2 | Final Z | Largest final entry error | Cumulative branch probability |
| ---: | ---: | ---: | ---: |
| 2 | 0.9095935730 | 1.6799e-4 | 0.062637 |
| 4 | 0.9094096117 | 4.1896e-5 | 0.061030 |
| 8 | 0.9093637517 | 1.0468e-5 | 0.060229 |

The direct final Z was 0.9093484766. This measures splitting error on one
problem. It establishes neither infinite-tier convergence nor a speedup.
