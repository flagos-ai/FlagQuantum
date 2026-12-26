# Module execution route map

Status: working route map after the opt-in `backend="auto"` and `method="auto"`
slices. It is a design and review aid for the next PyTorch executor candidate,
not a new public API. The selection proposal is
[`API_CHANGE_PROPOSAL_DEFAULT_EXECUTION_SELECTION.md`](API_CHANGE_PROPOSAL_DEFAULT_EXECUTION_SELECTION.md).

## Terms

Three different things were previously all called "backend". Use these terms in
the selector and in tests:

| Term | Meaning | Examples |
| --- | --- | --- |
| **method** | Simulation representation | `statevector`, `mps`, `tensor_network` |
| **backend** | Implementation family | `pytorch`, `jax`, `triton` |
| **executor** | Concrete implementation used for one call | PyTorch statevector autograd, native statevector reverse, JAX statevector kernel, PyTorch MPS |

The current `select_backend_by_cost` planner name is historical: it selects a
**method**, not a backend or executor. A complete route identity is
`(method, backend, executor)`. The existing selectors decide method and backend;
they do not yet have an executor field. That missing field is the main gap this
map exposes.

## Entry points

| Entry | First function | Returns | Route owner |
| --- | --- | --- | --- |
| `module(...)` | `nn.Module.__call__` → `Module.forward` | tensor | ordinary PyTorch call; forward hooks run |
| `module.execute(...)` | `Module.execute` → `_execute_impl` or `_execute_auto_method` | `ExecutionResult` | result path; does not run `forward` hooks |
| `fq.train(module, ...)` | `training.train` → `_training_update` | `TrainingResult` | training coordinator; eager or whole-step compiled |
| `fq.run(circuit, ...)` / `circuit.run(...)` | `_api.run` → `runtime._run.run` | `ExecutionResult` | separate stable Runtime path; does not use the Module selector |

`fq.run` has its own planner and executor path. It shares planner components but
must not be described as going through `Module.forward`; the two paths meet at
the planner and executor boundaries, not at an entry point.

## Ordinary tensor-call path

```text
module(...)
  -> torch.nn.Module.__call__
  -> Module.forward (validate inputs/parameters)
       |
       +-- backend="auto" or method="auto" --> _forward_auto_tensor
       |
       +-- backend="pytorch", method in {statevector,mps,tensor_network}
       |                                      --> _forward_local_tensor
       |
       +-- backend="jax", no fallback/debug   --> _forward_jax_tensor
       |
       +-- otherwise                          --> Module.execute(...).require_value()
```

`_forward_auto_tensor` is the only wrapper that combines both auto axes:

```text
_forward_auto_tensor
  build one Circuit and its IR
  if method == "auto": _select_auto_method -> selected method
  with _auto_resolved_method(selected method):   # temporary policy view
      if backend == "auto": _select_auto_backend -> selected backend
      dispatch:
        jax       -> _forward_jax_tensor
        pytorch   -> _forward_local_tensor (statevector / MPS / TN)
        otherwise -> _execute_impl (build result metadata)
```

The temporary policy view is a private implementation mechanism. The requested
policy is restored after the call; it is not a second user-visible policy.

## Result-call path

```text
module.execute(...)
  -> validate
       |
       +-- method=="auto" --> _execute_auto_method
       |                       build, select method, resolve policy for the call,
       |                       then _execute_impl; attach method_selection
       |
       +-- otherwise      --> _execute_impl
```

Inside `_execute_impl` (with the method already concrete):

```text
_execute_impl
  build (unless _program was supplied)
  ensure IR, snapshot, observe topology
  backend == "auto" ? _select_auto_backend : explicit backend
  selected backend == "jax" -> _jax_value (existing authorized fallback contract)
  effective world size > 1, method statevector
       -> execute_torch_distributed_statevector_reverse
  else local:
       statevector -> circuit.state(refresh=True)
       mps         -> run_mps
       tensor_network -> run_tensor_network
       observable -> hamiltonian energy or expectation_z
  construct ExecutionResult and its diagnostics
```

`_forward_local_tensor` has a parallel value-only version of the local
statevector/MPS/TN branch. Both paths must keep producing the same numerical
route; adding a new executor only to one of them is a route bug.

## Selection order

1. Explicit values are authoritative. `backend` and `method` that are not
   `"auto"` bypass their respective selector.
2. If method is auto, `_select_auto_method` calls the existing
   `select_backend_by_cost` with the expectation target, live derivative demand,
   precision, declared batch, world size and memory limit. It selects
   statevector, MPS or tensor-network. The cache key is
   `(builder_program_signature, derivative demand)`.
3. If backend is auto, `_select_auto_backend` uses the recorded CPU or CUDA
   evidence selector. CPU evidence considers PyTorch and JAX. CUDA evidence
   considers PyTorch, JAX and, for complex64 statevector requests with matching
   evidence, Triton. Requests without matching evidence keep PyTorch.
4. After the concrete method and backend are known, an executor is needed. The
   present code still chooses the executor implicitly in `_execute_impl` and
   `_forward_local_tensor` (for example statevector autograd versus reverse).
   Native reverse at world size one is not yet a candidate.
5. If no eligible route exists, fail closed; do not substitute another
   representation, precision, device or executor.

The order matters: method auto is resolved before backend auto, and the backend
selector must see the concrete method. `_auto_resolved_method` applies that
view for the call without mutating the saved user policy.

## Current executor inventory

| Executor | Method | Backend | Entry(s) | Notes |
| --- | --- | --- | --- | --- |
| `torch_statevector_autograd` | statevector | pytorch | `_forward_local_tensor`, `_execute_impl` | current default; value through state and ordinary autograd |
| `torch_mps` | mps | pytorch | same two | `run_mps` |
| `torch_tensor_network` | tensor_network | pytorch | same two | `run_tensor_network` |
| `jax_statevector_kernel` | statevector | jax | `_forward_jax_tensor`, `_execute_impl` | existing explicit/opt-in route, not expanded in the PyTorch-first slice |
| `triton_statevector` | statevector | triton | `_execute_triton` (`module_support.py`) via `fq.run` | `execute_local_triton`; CUDA complex64/complex128; auto-selectable from matching CUDA evidence (complex64 Triton rows recorded; complex128 statevector evidence has no Triton cost) |
| `triton_tensor_network` | tensor_network | triton | `_execute_triton` via `fq.run` | `triton_replay.execute_circuit`; CUDA complex64/complex128 |
| `triton_mps` | mps | triton | `_execute_triton` via `fq.run` | `run_native(mode="mps")`; CUDA complex64/complex128 |
| `runtime_density_matrix` | density_matrix | pytorch (and `torch` alias), `auto` resolved to pytorch, jax for noiseless unitary circuits, or triton on CUDA | `_execute_density_matrix` (`module_support.py`) via `fq.run` outputs | z, z_sum, hamiltonian; JAX density is pure-state unitary only; Triton CUDA complex64/complex128 |
| `torch_statevector_reverse` | statevector | pytorch | only `_execute_impl` world_size > 1 | `execute_torch_distributed_statevector_reverse`; the same callable accepts world size one but is not selected locally |
| `torch_compiled_training_step` | statevector | pytorch | `fq.train` only | `_training_program` / `compile_training_callable`; currently gated by `_MIN_COMPILED_STEPS=None` |

`hybrid_statevector_expectation` is a private structured-frontend custom op. It
is not a Module route today and must not be described as one.

### Triton backend: Runtime route with an explicit Module adapter

Triton has an explicit Module adapter (`_execute_triton` in
`module_support.py`) that calls the existing Runtime route with the Module
policy options. It serves an explicit `backend="triton"` request and can also be
selected by `backend="auto"` for CUDA complex64 statevector requests whose
recorded evidence makes it the total-cost winner.

The Runtime route is:

```text
fq.run(circuit, options=ExecutionOptions(backend="triton", device=..., method=...))
  -> runtime planner / ExecutionPlan
  -> plan_execution.py
       statevector     -> execute_local_triton
       tensor_network  -> executors/tensor_network/triton_replay.execute_circuit
```

Its admission differs from the PyTorch route and must not be flattened into the
same assumptions:

- device must be `cuda` or `flagos`; there is no CPU Triton route;
- the unified route requires world size one and declared batch one;
- on CUDA it supports statevector, MPS, density_matrix and tensor_network; on
  FlagOS/TLE only statevector is admitted;
- CUDA statevector, MPS, density_matrix and tensor_network routes accept
  complex64 and complex128; the FlagOS/TLE statevector route remains complex64;
  noise and shots are rejected;
- the capability registry marks Triton as single-device, autograd-capable but
  not distributed.

Some CUDA statevector calls additionally take the adaptive/replay path selected
inside `plan_execution.py`; this is an inner executor detail, not a new public
method. The Triton TLE (`device="flagos"`) statevector route is labelled
`triton_tle_statevector` by the Runtime.

The Module adapter binds the circuit through the same builder as the PyTorch and
JAX branches, calls `fq.run` with the policy options, and builds the Module
`z`, `z_sum` or `hamiltonian` observable from the Runtime expectation outputs.
The same limits as the Runtime admission apply: statevector and tensor network,
CUDA or FlagOS device, world size one and declared batch one. `fq.train` uses
this forward path unchanged.

### PyTorch statevector executor candidate

The first candidate was the local branch of the existing
`execute_torch_distributed_statevector_reverse` (world size one), not a new
kernel and not a new public backend. A pre-implementation probe showed it
accepts the compiled Module Circuit and matches the current value and parameter
gradient at batch one. A declared batch (`bsz > 1`) raised a shape-validation
error in that probe, so batch eligibility must be established separately.

That candidate is **not accepted yet**. A direct value-plus-gradient probe on
this checkout measured it 4.3–7.1 times slower than the current statevector
autograd path over six width/depth shapes (width 2/4/6, depth 1/3). The existing
[`native_adjoint_training_cpu_20261103`](../../artifacts/validation/native_adjoint_training_cpu_20261103/README.md)
campaign independently records a slower native-adjoint time to quality than
the ordinary `fq.train` path. The direct call currently repeats planning and
template work per call; until a cached-component implementation and a fresh
end-to-end probe produce a win, the executor must stay out of the selector.
Availability, matching gradients and a reusable template are not speed
evidence.

It must be selected **inside** the PyTorch statevector family:

```text
method=statevector, backend=pytorch
    ├── executor=torch_statevector_autograd
    └── executor=torch_statevector_reverse     <-- candidate
```

This is an executor selection, not a new `backend` value and not a new `method`.
The selector must filter by at least: local world size, declared batch,
observable form, gradient demand, noise/dynamic instructions, parameter layout,
and compiled-builder support. Any unsupported combination stays on the
autograd executor with an exclusion reason. It may not switch representation or
precision to make the reverse executor fit.

## Cache and invalidation

| State | Owner | Key/invalidation |
| --- | --- | --- |
| Static builder program | `_builder_program`, `_builder_program_signature` | builder, input shape/dtype/device, policy/precision context; values are not in the key |
| Bound Circuit | `_builder_bound_circuit` | rebound by `_bind_current_builder`; state cache cleared, compiled program kept |
| Method auto decision | `_auto_method_selection`, `_auto_method_signature` | builder-program signature + derivative demand |
| Backend auto decision | `_auto_route_selection`, `_auto_route_signature` | builder signature + demand + horizon + method/observable/qubits; break-even count may re-check |
| Executor decision | not implemented yet | should use the same value-independent signature and `_reset_auto_selection` |
| JAX kernel / training program / state masks | their existing owners | existing signatures; do not create a parallel registry |

Values and remaining optimizer steps are never cache keys. `set_runtime_policy`
and `_apply` reset the auto selection state; the builder signature changes on
policy, precision, dtype, device and shape changes.

## Invariants before adding an executor

1. Add the candidate to the route decision, not a third top-level dispatch in
   `forward`, `execute` and `fq.train` independently.
2. `forward` and `execute` must select the same numerical executor for the same
   request. They differ only in whether they build result metadata.
3. One call builds or reuses one bound Circuit. Selection consumes that IR; it
   must not build a second Circuit or re-run the builder.
4. The executor result must be adapted to the existing Module shape contract.
   The native reverse callable returns a scalar value; the current Module
   z_sum path returns shape `(1,)` for an unbatched circuit.
5. A selected executor that fails is not a silent fallback to autograd. Only
   the existing authorized fallback policy may change an implemented route.
6. No hidden device transfer, precision change, approximation or representation
   substitution. Unsupported combinations stay on the explicit conservative
   route and are reported as exclusions.
7. Add a numerical equivalence test over the derivative-demand masks, the
   current default and the candidate, plus an eligibility test for each
   rejection reason. Do not add an executor before it has a cost/evidence row.
8. The compiled-training gate and distributed branch remain where they are.
   The candidate slice must not turn them on as a side effect.

## Known route observations

- `execute()` is not the same call as `forward()`: it does not run
  `nn.Module` forward hooks. Do not route `fq.train` callbacks through it
  without accounting for that existing contract.
- `_training_exclusion` currently rejects non-PyTorch backends and non-statevector
  methods from compiled training. Auto method therefore falls back to the eager
  training path; do not count that as a selector failure.
- The current backend-auto evidence and its `execution_selection` diagnostics
  were measured before the executor layer exists. They remain the record for
  PyTorch/JAX family choice, not for the new PyTorch executor choice.
- The current `method="auto"` uses the planner's heuristic cost model. It is not
  measured evidence for MPS/TN speed and must not be presented as such.
- Triton is supported by the Runtime `fq.run` planner and executors through the
  Module adapter. Auto selection now uses method-aware CUDA evidence for
  statevector, MPS, density_matrix and tensor_network; the new method artifacts
  record Triton costs in both complex64 and complex128. A method/precision
  without a matching row still stays on PyTorch, and a future ExecutionOptions
  method without evidence fails the coverage contract.
- A concrete `ExecutionOptions.device` on `fq.Module` is validated against the
  module/input tensor device in `_build`; a mismatch raises `CapabilityError`
  instead of silently executing on the actual device. `tests/unit/test_module_call_matrix.py`
  exercises the backend × method × device × precision cartesian product
  (successful CPU routes plus fail-closed unsupported routes).
