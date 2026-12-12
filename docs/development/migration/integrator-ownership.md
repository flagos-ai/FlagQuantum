# Time integrator implementation ownership

Before evidence-validator correction: quality job143420443305 rejects the two
historical integrator evidence paths after the original implementation splits.
Keep frozen contract identifiers unchanged; resolve every explicitly recorded
split destination and require all destinations to exist. Do not select only
one algorithm or reinterpret scientific evidence as newly qualified. Add a
regression that removes each destination and requires rejection.

Validation: complete parity/source-relocation/scope62cases pass5.35seconds,
zero skips. Live parity contract and generated document check passes unchanged.
All split owners are required; missing policy or either fixture algorithm
rejects the original historical evidence identifier. Ruff/Black/diff pass.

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
