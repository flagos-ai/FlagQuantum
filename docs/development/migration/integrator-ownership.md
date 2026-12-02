# Time integrator implementation ownership

Before implementation: convert dynamics/integrators.py into the planned owning
package. Keep method metadata, validation and active interval dispatch in its
initializer; place Runge-Kutta, Crank-Nicolson and Krylov methods in their own
modules. These are single-device numerical paths. Preserve function bodies,
operation order, tolerances and solver policy. Pass shared restart/substep policy
explicitly from dispatch so runtime monkeypatches retain their established effect.
Delete the old file without forwarding; the same namespace remains an active
orchestrator, not a duplicate implementation facade. No new public exports.
Run full dynamics integration/gradient/refusal consumers before qualification.

Validation: initial complete integrator/gradient/control cases 287 passed in 3.61 seconds. Broader complete Lindblad/Rydberg/matrix-free/workflow selection 940 passed in 49.70 seconds, zero skips. Frozen vocabulary, architecture boundaries, source relocation and retired-import checks pass; original numerical assertions and solver refusal tests unchanged. Final integrated publication, artifacts and remote timing remain pending.
