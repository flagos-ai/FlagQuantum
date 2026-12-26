# Default automatic execution selection

Status: proposed for API-owner review. Tracking issue: #930. This proposal is
the default-behaviour successor to
[`API_CHANGE_PROPOSAL_MODULE_EXECUTION_SELECTION.md`](API_CHANGE_PROPOSAL_MODULE_EXECUTION_SELECTION.md).
That proposal adds an opt-in `backend="auto"`; this one asks for automatic
selection to be the ordinary path. Neither proposal changes a default without
approval.

Implementation note: the opt-in slice now exists. A `backend="auto"` Module
chooses among the recorded candidates: PyTorch and JAX for matching CPU or CUDA
development evidence, and additionally Triton for matching CUDA complex64
statevector evidence. Unmatched requests stay on PyTorch and report why.
`fq.train` supplies one fixed `expected_calls` horizon. The stable default is
still PyTorch; the default switch described below remains unapproved.

The next slice adds `method="auto"` for the PyTorch representation choice. It
reuses the existing `select_backend_by_cost` planner to rank statevector, MPS
and tensor-network from the circuit's interaction structure, gradient demand
and declared memory limit. The chosen method is applied only for the call and
reported in `runtime["method_selection"]`; the request policy is restored
afterwards. JAX is not extended in this slice and remains an explicit opt-in.

The current entry, selection, executor and cache responsibilities are laid out
in [`MODULE_EXECUTION_ROUTE_MAP.md`](MODULE_EXECUTION_ROUTE_MAP.md). The next
PyTorch executor candidate is selected inside the existing
`method=statevector, backend=pytorch` family; it does not add a backend or
method.

## User outcome

An ordinary user, or an agent writing an ordinary research script, should not
have to know which executor is fast. The user describes the physics and the
PyTorch usage; FlagQuantum picks the implementation:

```python
import flagquantum as fq
import torch

def build(theta, features):
    return fq.Circuit(2).ry(0, theta[0] + features[0]).cx(0, 1)

model = fq.Module(build, 1, init=torch.tensor([0.2]))
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
for _ in range(20):
    optimizer.zero_grad(set_to_none=True)
    loss = model(torch.tensor([0.1])).square().mean()
    loss.backward()
    optimizer.step()
```

This is the same public workflow that runs today. The change is below it: it
must stop defaulting to one implementation when a supported, measured, faster
implementation fits the same request.

The latest refreshed CPU matrix is
[`artifacts/validation/module_auto_selection_cpu_20261225/`](../../artifacts/validation/module_auto_selection_cpu_20261225/README.md).
Its explicit JAX steady medians are lower than the default in all 50 recorded
case/demand rows, but the untouched default still meets **0/50
default-accessibility budgets**. The matrix now also measures the opt-in
`auto` route: it meets 5/50 auto-accessibility budgets; public-overhead passes
fall to 1/50 on this run. The short matrix horizon is below many recorded
break-evens, so auto correctly keeps the cheaper total-cost PyTorch route
there. The fast route exists; the default call does not reach it. A benchmark
or an agent that uses the documented ordinary path therefore measures the
conservative path, not the work that was optimised.

## Why the current defaults cannot deliver the optimised paths

The defaults select an implementation, not a requirement:

- `RuntimePolicy` defaults to `ExecutionOptions(method="statevector",
  backend="pytorch")` in `flagquantum/runtime/policy.py`.
- `RuntimeConfig` carries `backend="pytorch"` and `device="cpu"` by default.
  The shared resolver overlays this source after the call and policy sources,
  so an unset request is turned into an implementation pin before planning.
- `fq.Module.execute` and its local fast path dispatch on
  `policy.backend`/`policy.method` themselves instead of asking the shared
  planner. `fq.run` has representation selection (dense, MPS, tensor network)
  but the Module path bypasses that selection as well.
- Executor-level optimisations are mostly reachable only by naming an
  implementation: the JAX kernel needs an explicit JAX policy; the native CPU
  adjoint/autograd operator needs its private fused entry point; compiled
  training needs a separate compilation request. Nothing chooses these from
  the shape, dtype, device, gradient demand and expected reuse.

Adding another fast kernel does not change this picture. The missing layer is
one dispatcher that turns the request into a supported implementation.

PyTorch is the model to copy in principle, not in implementation. A PyTorch
user writes `module(x)` and does not name a CUDA kernel. The operator's tensor
metadata (device, dtype, layout, autograd demand) selects a registered
implementation. Explicit choices such as a device or a compile wrapper remain
available, but they are exceptions. FlagQuantum currently exposes the
implementation choice as the normal user decision and calls the resulting
default safe.

## Proposed contract

Keep the existing public fields and signatures. Change what an unspecified
request means and add no new public name for this feature.

- An unspecified `ExecutionOptions.backend` and `method` mean **auto**, not a
  particular implementation. The same applies when a `RuntimePolicy` is built
  without options. `ExecutionOptions(backend="auto")` and the automatic default
  are the same request.
- `device`, `precision`, `observable`, `require_gradients`, `memory_limit_bytes`,
  shots and the program's declared batch are **constraints**. Auto selection
  may not change any of them to make a candidate fit.
- Explicit `backend`, `method` or `device` values keep today's precedence and
  bypass selection. An explicit choice that is unsupported still fails exactly
  as it does today. Setting the old explicit values is the opt-out that keeps
  the previous behaviour.
- Auto selection is a normal, pre-execution choice. It is not a fallback and
  must not set `fallback_used`. A selected implementation that later fails
  does not silently switch to another one; that remains governed by the
  existing authorized-fallback contract.
- No representation, precision, device transfer or approximation is chosen
  merely for speed. Exactness, declared memory limits and gradient support are
  hard eligibility conditions.
- Old checkpoints keep their explicit or previously-defaulted implementation
  choice. A checkpoint written by the new default stores "auto" in the
  existing backend field and re-evaluates eligibility on its destination; it
  does not persist a machine-specific kernel. The checkpoint schema and the
  existing `execution_options`/`runtime_policy` serialization versions do not
  change. A pre-change runtime reading such a checkpoint refuses it through
  its existing unsupported-value path; downgrade instructions say to pin an
  explicit policy before saving.

This is a default-behavior change, so it needs a reviewed compatibility note,
release notes, the opt-out above and fresh acceptance evidence before the
default is switched. The value `"auto"` already exists in `ExecutionOptions`;
this proposal adds no enum member or root export.

## Selection algorithm

Selection reuses `RuntimePolicy`, the shared option resolver, the capability
checks and the existing executor and derivative diagnostics. It does not add a
second registry of truth or a second IR.

1. **Describe the request.** Build the canonical IR, binding shapes, dtype,
   device, observable, batch size, world size, memory limit and the derivative
   demand actually implied by grad mode and `requires_grad`. `eval()` alone
   does not imply no gradients. A caller-provided `require_gradients` is a
   constraint, not a substitute for the live demand.
2. **Enumerate the routes that actually exist.** A route is a supported
   combination of representation, executor and derivative method, for example
   statevector × PyTorch eager, statevector × compiled/native CPU adjoint,
   statevector × JAX JIT, tensor network × Triton, or sharded statevector.
   Candidate facts come from the owning capability declarations; this layer
   does not maintain a second list of which gates a backend supports.
3. **Filter by capability.** Reject routes that lack an operation, observable,
   dtype, device, batch shape, world size, gradient order or memory
   headroom. Record each rejection with its stable reason. Refuse when no
   eligible route satisfies the request.
4. **Price the eligible routes.** Use the reviewed workload calibration for
   this request class and the expected number of completed calls:

   ```text
   expected_total = cold_start + expected_calls * steady_state
   ```

   The cold term includes tracing, compilation, allocation and first-use
   variants. The steady term includes the quantum computation, any derivative
   recomputation, wrapper work and transfers. `fq.train(steps=N)` supplies
   `expected_calls=N` once for the whole training invocation; it is not
   recomputed from the remaining step count, because a key that changes every
   step would invalidate the choice every step. A single direct Module call
   treats the horizon as one.
   For repeated direct calls, the already-cached signature may be rechecked
   when its observed call count passes a calibration-owned crossover; this is
   the same deterministic reuse idea as a compilation cache, not per-step
   timing. Calibration lookup is O(1) and never runs timers inside an
   optimizer update.
5. **Choose deterministically.** Take the cheapest eligible route. Break ties
   by declaration order and record the tie; do not depend on dictionary order,
   process timing or random startup state. A workload without reviewed
   evidence keeps the conservative eager PyTorch route and says
   `no_matching_evidence`, rather than guessing from a kernel microbenchmark.
6. **Reuse the decision.** Cache it with the same topology, binding shape and
   dtype, device, observable, precision, policy, grad demand and world-size
   key that invalidates a compiled program. A changed key re-selects.
   Selection inside one call is fixed for that call.

The scheduler must price one-call and repeated work differently. Selecting a
JIT route for a cold, single call can make the ordinary path slower even when
the kernel is faster. This is why "always prefer the fastest kernel" is not a
complete answer and why `expected_calls` belongs in the request.

### Reuse boundaries

The selector must sit on the existing compiled-program ownership, not beside
it. Otherwise the eager path pays for a second copy of the program and the
selection itself becomes the reason the default is slow.

| Object | Owner and lifetime |
| --- | --- |
| Canonical IR, instruction topology, parameter-slot table | The builder program (`_builder_program` / `_builder_program_signature`) compiles it once per signature and reuses it. The selector consumes that IR; it must not call the builder or construct another program to ask what the topology is. |
| Bound `Circuit` | `_builder_bound_circuit` is reused; `_bind_current_builder` replaces only the current values. Selection must not allocate another `Circuit` for the same call. |
| Candidate list, eligibility, cost row and route decision | Cached by the value-independent signature: builder-program signature plus observable, live grad demand, world size and the fixed `expected_calls`. A parameter value, step index or remaining-step count is not a key. |
| JAX kernel, compiled training program, backend program and statevector masks | Their existing owner keeps them keyed by the same kind of signature. The selector reuses those caches; it does not keep a parallel kernel registry. |
| State, values, autograd graph, loss and result | Always per call. These are value-dependent and must not be reused across optimizer steps. |

In particular, the decision must not be cleared by the state-only
`_invalidate_execution_cache(instructions_changed=False)` that
`_bind_current_builder` calls after a value change: that path retains the IR
and backend programs and discards only the numerical state. Re-select on a
changed policy, precision, `.to()`, dtype, device, batch or shape, world size,
observable, live gradient demand or user hook state; do not re-select because
the parameter tensor received a new value. `forward` and `execute` must use
the same decision for the same request; one must not silently choose a
different numerical route.

The hot path therefore does one cheap value-independent signature comparison
and one value binding. The full request, candidate tuple, cost lookup and
selection record are built only on a miss. That keeps the reuse guarantee
independent of the size of the circuit's instruction list.

## Making the decision visible

The caller must be able to see why the default behaved as it did without
importing a private module:

- `ExecutionResult.compatibility` keeps `requested_backend`,
  `selected_backend` and `fallback_used` (false for a normal auto choice).
- `ExecutionResult.runtime["execution_selection"]` contains `reason`, the
  exclusions keyed by route with stable reasons, `expected_calls`, and an
  `evidence_id` identifying the reviewed calibration row, or `null` when no
  row matched. The existing runtime diagnostics continue to name the actual
  executor and derivative method that ran.
- `fq.plan` and a Module's `execute()` use the same selection record. Docs can
  show the record; no new root export is required for diagnosis.

Examples of stable reasons are `explicit_request`, `no_matching_evidence`,
`cold_cost_exceeds_horizon`, `unsupported_operation`, `gradient_order_unsupported`,
`memory_limit_exceeded` and `fewer_than_expected_calls`. The exact spelling
belongs to the API proposal review.

## Hot-path costs the selector must not add

Choosing a fast route is necessary but not sufficient. At the widths and depths
of the public budgets, the following costs can be larger than the gate work.
They are part of this proposal because a default that selects a fast executor
and then pays them still fails the ordinary-workflow outcome.

- **Optional-stack discovery and import.** Checking whether JAX, Triton or a
  native extension is available must not import the stack, enumerate devices
  or initialise a runtime on every call. Use cheap module availability first,
  import only a candidate that can be selected, and cache the result. Import
  time is part of the cold cost of a route and can be seconds for JAX.
- **Request construction and signature hashing.** The hot path should compare
  an already cached value-independent signature and only build the full
  request, candidate tuple and cost lookup record on a miss. Values, step
  numbers and the remaining step count must not enter the key.
- **Per-call validation.** `_validate_module_call_arguments`,
  `_builder_tensor_inputs` and `_refuse_non_finite_bound_parameters` run on
  every binding today. The last one scans every instruction parameter. Keep
  the validation because it owns the angle domain, but compile its slot table
  with the builder program and avoid rebuilding dictionaries or sorting the
  same parameter set again. Do not trade a correctness check for speed.
- **Result, provenance and diagnostic construction.** `execute()` builds an
  `ExecutionResult`, topology metadata, provenance and runtime summaries, and
  `_observe_topology` recomputes a hash over the instruction list. These are
  not free. Keep the value-only forward path free of them, cache value-
  independent topology facts by the builder signature, keep IR snapshots
  deferred, and materialise audit fields only for a caller that asked for a
  result. A callback or the final training step must not make every earlier
  step pay for audit data.
- **Inner specialisations below the selected backend.** "Torch statevector" is
  not one implementation: fused rotations, diagonal graphs, Clifford matching,
  product-state cuts, native adjoint segments and CUDA replay are selected by
  feature probes, environment flags and shapes. A route selector that stops at
  the backend name can select a fast family and still run its slow inner
  path. The effective route must include the chosen specialisation, and a
  measured optimisation must be a default-eligible candidate at that level,
  not a private environment flag or an opt-in benchmark switch.
- **Derivative demand and compiler variants.** Value-only inference,
  parameter-only, input-only and both-gradient calls must not share one
  expensive compiled variant. Infer the demand from grad mode and
  `requires_grad`; compile only the variants used; never infer it from
  `train()`/`eval()` alone. A new derivative variant is a cold compilation
  cost and belongs in the horizon calculation.
- **JIT and compile churn.** Changing batch shape, dtype, device, grad mode,
  captured tensor constants or Python control flow can retrigger tracing or
  `torch.compile` guards. Keep the signature stable, use the existing
  declared-batch contract rather than implicit shape inference, and do not
  let noisy selection flip routes inside a training call. The cost of a
  recompile is part of the route cost.
- **Device synchronisation and host copies.** `float(loss)`, `.item()`,
  `.cpu()`, `.tolist()`, printing, progress logging and callbacks can force a
  synchronisation on an accelerator. Keep loss history on its device and
  transfer it once after the loop; make logging and per-step callbacks
  explicitly opt-in and report their cost. Host-to-device copies of features
  and device-to-host copies of diagnostics are per-step costs.
- **State allocation, initialisation and readout.** A dense state is allocated
  and cleared before it is evolved, and a wide readout can materialise more
  than the requested observable. Report state preparation and readout in the
  route cost instead of pricing only gate application. Reusing a state buffer
  is allowed only where it preserves the autograd graph and value semantics;
  a stale or aliased buffer is not a performance option. Avoid result copies
  that keep a large state or graph alive for the whole loop.
- **Batching.** A declared input batch is usually much cheaper than a Python
  loop of calls. The selector must price the batched route and the shape
  variation it causes, not assume every call has the same scalar shape.
- **Optimizer and whole-step work.** `zero_grad`, Adam state updates, the
  objective and the classical layers are part of time-to-a-trained-result.
  Route selection that only speeds the quantum forward, while the training
  loop still builds results or runs an uncompiled optimizer, can miss the
  measured budget. Whole-step reuse remains owned by the existing training
  program; the selector must not create a second loop.
- **Distributed cost.** Process-group setup, layout planning and collective
  latency dominate one-step measurements. Cache the plan, do not initialise or
  probe the process group per call, and price communication separately for
  the world size that actually exists. A single-device ranking is not
  evidence for a distributed route.
- **Calibration credibility.** A table measured on one machine, thread count
  and process state is not a portable ranking. Record the hardware class,
  thread configuration, precision and cold/warm definition; use repeated
  processes and report dispersion. Calibration overhead must not be
  presented as a steady-state call cost. When no reviewed row matches the
  destination, use the conservative default rather than an unrelated row.

The general rule is: cache everything value-independent, never cache anything
value-dependent, and make every remaining per-call cost visible in a named
counter or a reviewed budget.

## Delivery and evidence gate

The change is too broad for one default flip. Deliver it in this order:

1. **Selector behind the existing auto value.** Accept `backend="auto"` for
   Module consumers and route it through the shared planner. Keep today's
   default while eligibility and diagnostics are tested. This is the
   implementation of #930's opt-in proposal.
2. **One path.** Make Module call the same selector and executor that `fq.run`
   uses for the eligible cases. Do not keep a Module-only backend check as a
   second source of truth. Reuse the compiled builder, cache and derivative
   demand already owned by the existing boundaries.
3. **Evidence and cost table.** Record reviewed cold/steady costs by request
   class and expected-call horizon. Add the public-path timing rows the
   existing benchmark matrix proposes. No row may be inferred from an
   internal-kernel timing.
4. **Switch defaults.** After review, make an omitted backend/method mean auto
   in `RuntimePolicy` and in the shared resolver's runtime-config defaults.
   Update quick starts, examples, AGENTS guidance and benchmark drivers so
   they call the ordinary interface without implementation flags. Keep an
   explicit pin as the opt-out.
5. **Gate delivery on accessibility.** Every claimed optimisation must add or
   update its route's eligibility facts, cost evidence and a public-interface
   fixture. A route that only a private import can reach is not delivered.
   The default-accessibility budget (`default <= 1.25 * best measured public
   route + 5 us`, proposed in the execution plan) becomes part of the reviewed
   matrix. CI must fail on missed correctness, determinism and accessibility
   checks before a performance claim is made.

This is the mechanism that prevents the same gap recurring: an optimised
kernel is not "done" when its internal benchmark is fast; it is done when the
default public call selects it for the declared workload and the measured
total cost, including startup, beats the previous default.

## Acceptance fixtures

- With JAX available and a repeated workload where the evidence says it wins,
  an ordinary `fq.Module` call selects it; with one cold call and no matching
  evidence, the same request stays on eager PyTorch and explains why.
- `fq.train(steps=N)` uses the horizon to choose; a standalone call does not
  silently pay the training-only startup.
- An unusable JAX route (missing package, unsupported gate, unsupported
  observable, wrong precision or device, higher-order derivative, memory over
  limit) is excluded with its reason and never runs or silently falls back.
- Changing topology, dtype, device, batch shape, grad mode or policy
  invalidates the cached choice. A repeated unchanged call reuses it and does
  not time anything during an optimizer step.
- Explicit backend/method/device choices are unchanged, and the old explicit
  policy is the opt-out. Old checkpoint reading and a new auto checkpoint
  round trip preserve values, gradients, optimizer slots and the request.
- The selected route's values, parameter and input gradients and optimizer
  trajectories agree with an independent reference. Selection itself never
  changes precision, device or approximation.
- Every existing "fast route" listed by the capability catalog has a public
  caller that reaches it through auto on its declared workload, or is marked
  unsupported for auto by name. A private-import-only route does not count.

## Alternatives considered

**Keep explicit selection.** No default change and no new behaviour. It leaves
the measured gap and still asks every researcher and agent to discover the
fast implementation. Rejected.

**Improve only the PyTorch path.** Valuable and independent; it makes the
safe default better but cannot expose a measured JAX, Triton, native-adjoint
or distributed route. It would keep the "fast route exists but is not the
default" failure. Not sufficient alone.

**Opt-in auto, as in the existing proposal.** A necessary intermediate step;
still requires the user or agent to know that `auto` is the right value and
that a particular route is worth requesting. It does not meet the
out-of-the-box outcome.

**Always choose the fastest measured kernel.** Rejected: ignores eligibility,
startup cost, one-call horizons, precision/device constraints and the
no-silent-fallback rule. Default auto must be evidence-based and
capability-filtered, not a timing tournament inside every call.

**Default auto with explicit override.** Recommended. It is the PyTorch model:
ordinary calls ask for semantics, the runtime selects the implementation, an
explicit request still pins it, and the selection is explainable.
