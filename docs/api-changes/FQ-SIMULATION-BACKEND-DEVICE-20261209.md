# Unified simulation backend and device selection

## Decision and status

On 2026-12-09 the human user agreed to the backend/device matrix below,
including JAX and keeping FQ C++ CPU kernels inside the Torch CPU route, and
requested a PR, then explicitly requested implementation in the same PR. This
authorizes the design and bounded implementation, not hardware certification
or API-owner merge approval. This PR adds route validation, unified local JAX
statevector execution, real-valued VJP bridging, CPU named-input training and
plan replay tests. The user subsequently required all six routes with hardware
tests and accepted device routing verification in dedicated hardware lanes.
TLE/FlagOS now has a complex64 matrix executor: forward and reverse state
application use TLE; matrix construction and matrix VJPs use Torch. It supports
static unitary gates on one device without batching, noise or shots. Admission
queries the active FlagTree target and requires its TLE load primitive. FlagOS
is never universally mapped to CUDA. Hardware certification remains pending
until the dedicated lanes execute on real devices. Public signatures and schema
versions stay unchanged.

The user subsequently assigned further TLE/FlagTree completion to colleagues.
This PR preserves the experimental starting implementation and prepares its
[implementation handoff](../development/TLE_FLAGTREE_HANDOFF.md). Vendor device
interoperability, kernel compilation and hardware acceptance remain explicit
receiving-owner work; the six-route interface does not imply equal maturity.

| Backend | Device family | Route |
| --- | --- | --- |
| `torch` | `cpu` | Torch CPU with eligible FQ C++ optimizations |
| `torch` | `cuda` | Torch CUDA |
| `torch` | `flagos` | Torch-FL |
| `triton` | `flagos` | Triton-TLE |
| `jax` | `cpu` | JAX CPU |
| `jax` | `cuda` | JAX CUDA |

These are target built-in combinations, not operation-coverage claims.
`jax`/`flagos` and `triton`/`cuda` require separate admission decisions.

## Public configuration

Use ExecutionOptions.backend, ExecutionOptions.device and ExecutionOptions.method
through the existing fq.plan/fq.run options parameter. The later
[authorized breaking rename](FQ-SIMULATION-METHOD-20261210.md) replaces the original
mode selector without an alias or compatibility reader. This supersedes the
original decision to preserve selector spelling in #1407.

Preserve `None` inheritance, field precedence, `auto` defaults and device-index
forms such as `cuda:0`. An explicit backend overrides automatic engine
preferences. Resolve the route once after options precedence, then validate
complete workload capabilities before constructing an executable plan.

## Code ownership and call structure

```text
Circuit / Module / CircuitIR
            |
ExecutionOptions -> runtime/options_resolver.py
            |
runtime/planner + backend_registry.py
  resolve route, check capabilities, construct plan
            |
runtime/plan_execution.py -> existing executors
  lifecycle, devices/ranks, gradients, results
            |
simulation/<representation>/
  gate updates, contraction, measurement and differentiation
            |
simulation/kernels/catalog + dispatch
  eligible Torch / C++ CPU / Triton-TLE implementations
```

- Extend existing registry/planning dispatch rather than adding a second
  backend registry, route manager, or six parallel simulator directories.
- Torch CPU, CUDA and FlagOS share representation algorithms and executor
  lifecycles wherever capabilities agree. Compute local platform adapters
  resolve actual hardware/runtime devices.
- JAX lifecycles remain in `runtime/executors/jax/`; mathematics remain in the
  existing Simulation representation-specific JAX packages. Preserve the
  PyTorch/JAX data and autograd bridges and shared user model interfaces.
- C++ code and wrappers remain in `simulation/kernels/native_cpu/`. Select
  them only when operation, dtype, layout and derivative requirements match;
  use general Torch CPU operators otherwise. Do not publish a `cpp` backend.
- TLE source stays in the existing kernel boundary. Reuse execution lifecycle
  and parameter/result semantics. Ordinary Triton compiled by FlagTree alone
  does not establish TLE execution. Partial TLE kernel coverage does not imply
  a complete simulator; declare and check admitted workloads explicitly.

## Failure, fallback and diagnostics

Invalid combinations use the existing validation error category. Missing
dependencies/devices and unsupported operations, precision or gradients use
the existing capability category, failing during planning when knowable.

C++ versus general Torch CPU is implementation selection within one route.
Switching TLE to Torch-FL is a route change, requiring the existing
`allow_backend_fallback` policy and requested/actual route reporting. Permission
alone does not implement a fallback: reject transitions without an admitted
implementation. Preserve current numerical policies for kernel-level fallbacks;
route diagnostics must not imply every operation used a TLE kernel.

Reuse plan/result evidence fields for resolved routes and authorized changes.
Any necessary serialized extension requires an explicit versioned compatibility
contract before implementation. Replay must not silently change routes. Kernel
diagnostics remain available without exposing catalog machinery as user input.

## Compatibility and migration

The current registry has `pytorch` and `torch` built-ins; JAX has separate
execution paths. Inventory their consumers before wiring unified selection.
Some internal cost models call representations backends: do not rename these
by global text replacement.

- New built-in selections use canonical `torch`; retain `pytorch` compatibility
  and readers for existing serialized artifacts.
- Preserve working legacy vendor-device routes, registered third-party
  backends and defaults during migration. The table defines new explicit
  built-in selection, not permission to remove existing extension contracts.
- Keep existing JAX entry points until the shared route has declared forward,
  gradient and replay parity.
- This PR introduces no deprecation/removal version. Any future protected API
  removal needs explicit release versions and the required migration window.
- Add release notes and reviewed contract deltas with runtime integration,
  never regenerate snapshots merely to make checks pass.

Existing supported CPU workflow retained as the compatibility baseline:

```python
import flagquantum as fq

state = fq.Circuit(2).h(0).cx(0, 1).state()
assert state.shape[-1] == 4
```

Implemented configuration for the admitted local JAX statevector scope:

```python
options = fq.ExecutionOptions(method="statevector", backend="jax", device="cpu")
result = fq.run(fq.Circuit(2).h(0).cx(0, 1), options=options)
assert result.statevector().shape == (1, 4)
```

## Delivery and acceptance

1. This PR contains route admission, JAX and Triton-TLE local executors,
   first-order training and serialized replay, as requested by the user.
2. Torch routes reuse existing CPU/CUDA/FlagOS execution. Unsupported TLE
   precision, representation, batching, noise and shots fail before execution.
3. Dedicated hardware route tests and commands are recorded in
   tests/gpu/SIMULATION_ROUTES.md. A selected lane fails if prerequisites are
   missing. CPU substitute tests prove the numerical autograd boundary only.

Runtime acceptance includes public plan/run execution, automatic/explicit plan
equivalence, replay, forward and gradient parity, one optimizer update for
supported training routes, capability failures and actual-route diagnostics.
Replacement tests swap an implementation without modifying consumers.
CPU tests cannot certify accelerator support: CUDA/FlagOS require device-bound
evidence. Distributed contracts, sharding semantics and release gates remain
unchanged.

Owners: Integration for API/compatibility decisions, Runtime for dispatch and
lifecycle, Simulation for numerics, Compute for device adaptation.
Implementation review and API-owner merge approval remain required.
