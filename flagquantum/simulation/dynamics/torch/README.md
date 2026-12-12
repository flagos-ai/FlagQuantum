# Torch dynamics numerics

The integrators/ package owns the Torch Runge-Kutta, Crank-Nicolson and Krylov
numerical steps. Shared integrator names, order, restart/substep policy and
interval dispatch remain in dynamics/integrators/. Dispatch passes the current
policy explicitly; the kernels do not select resources or execution policy.

Lindblad evolution, generators and adjoints currently remain at their published
locations under dynamics/lindblad/. Rydberg and Ising numerical implementations
also retain their existing locations. Their later migration must preserve public
signatures, serialized identities and numerical replacement seams.

JAX and Triton retain their reserved locations. This migration does not add
framework/device support. Triton/TLE kernels belong in simulation/kernels/triton/.
