# Maintaining simulation routes

The combinations in the [README](../../README.md#simulation-backends-and-devices)
share ExecutionOptions and representation implementations. This
document describes the unified single-device run/plan path, not every expert
Module, distributed or vendor interface. It adds no public capability API.

## Implementation and verification

Implementation availability and hardware verification are separate facts.
PR #1407 merged with successful required CI, but its independent GPU workflow
failed resource preflight and did not execute hardware tests. The table below
records that baseline; it is not a statement that older CUDA functionality has
never been tested. Promote a route only with evidence for that route and target.

| Backend / device | Unified implementation scope | Verification baseline from #1407 |
| --- | --- | --- |
| torch / cpu | Existing Torch modes; eligible C++ optimizations remain internal | CPU Bell state, both complex precisions, gradients, SGD and replay tested |
| torch / cuda | Existing Torch CUDA execution; mode-specific restrictions still apply | Unified route hardware lane pending |
| torch / flagos | Existing Torch execution with optional Torch-FL platform activation | Vendor-specific hardware lane pending |
| jax / cpu | Static unitary statevector, batch 1, one device, complex64/complex128, first-order gradients | CPU numerical, training and replay tests |
| jax / cuda | Same numerical scope as JAX CPU; requires CUDA JAX and CUDA Torch | Unified route hardware lane pending |
| triton / cuda | Static unitary statevector, batch 1, one device, complex64, first-order gradients | CUDA PyTorch and upstream Triton; dedicated hardware lane |
| triton / flagos | Experimental static unitary statevector, batch 1, one device, complex64, first-order gradients | CPU launch substitutes only; real TLE compilation and vendor interoperability pending |

For Torch, `cpu:0` is an alias for `cpu`. For JAX, an explicit `cpu:N` selects
one entry in JAX's local CPU device list and the plan retains the index for replay.
For example, set `JAX_NUM_CPU_DEVICES=2` before JAX initializes to expose
`cpu:0` and `cpu:1` in one process. Runtime evidence records the selected
`jax_device_id`. Returned Torch tensors use the host `cpu` device.

Unified JAX and Triton reject shots, noise, classical control and other
representations. Triton CUDA accepts constant explicit `unitary` instructions
on one or two ordered qubits in static circuits, including matrices emitted
by the Rust optimizer. Named runtime angle inputs use the ordinary gate
vocabulary and remain CPU scalars. External initial
states and higher derivatives are outside the scope of these routes.
The authoritative admission behavior lives in
`flagquantum/runtime/simulation_routes.py` and the existing input admission
modules. Do not introduce a second capability registry to maintain this table.

For static Triton CUDA plans, the automatic compiler policy uses the ordinary
optimizer and evaluates a native Rust candidate for long single-qubit runs when
the extension is installed. Candidate costs use the executor's gate grouping
rules, including CNOT fusion. The existing compiler environment override retains
its behavior. First execution prepares a bounded cache of small, constant scalar
gate matrices, while bound tensors are evaluated on every execution.

For eligible forward-only CUDA diagonal circuits, the executor compares the
32-gate greedy window with three bounded variants. It chooses a variant only
when estimated statevector traffic falls by at least two scans and three
percent. The process-local cache shares recent schedules across planning
estimates and replay. Measure the search against the greedy schedule with
`python benchmarks/statevector_triton_diagonal_regions.py --qubits 24 --depth 12 --layout grid --compare-search`.

## Ownership and change path

| Responsibility | Existing owner and location |
| --- | --- |
| Route admission, planning, replay and result evidence | Runtime: simulation_routes.py, planner/, plan_execution.py |
| Executor lifecycle and numerical implementation | Simulation: runtime/executors/, simulation/statevector/, simulation/kernels/ |
| Platform activation, physical devices and vendor forwarding | Compute: compute/local/flagos.py and registry.py |
| Compiler distribution, target and TLE primitives | Simulation: simulation/kernels/flagtree.py and provenance.py |
| Ownership policy | Existing config/team-ownership.toml; follow its most-specific path rules |

Torch devices share the Torch implementation; JAX devices share the JAX
implementation. Keep numerical code out of Runtime orchestration and platform
activation out of Simulation. Add optimized kernels behind existing dispatch.
Use the [TLE/FlagTree handoff](TLE_FLAGTREE_HANDOFF.md) for concrete integration
locations. Do not add a backend per chip or duplicate an entire simulator.

For a support expansion, change admission and its numerical implementation
together, add rejection and execution tests, then update the scope above. For a
vendor adaptation, keep changes in Compute unless a demonstrated compiler or
kernel incompatibility belongs to Simulation. Public schema or signature
changes follow the existing API approval process.

## Method implementation migrations

Moving numerics into a method's torch/, jax/ or triton/ directory changes its
implementation owner. Preserve method-level imports used by Circuit, Runtime,
algorithms and QEC consumers. A file move must not hard-code a framework in those
callers or bypass an existing numerical replacement boundary. Framework-specific
helpers remain inside their implementation package. Retained import adapters
must document their owner and removal conditions.

Runtime admission in simulation_routes.py remains authoritative for the unified
backend/device/method combination. Method-local dispatch selects eligible
cataloged operators within an admitted implementation; it does not select a
different simulation method, authorize a fallback or activate a device. Reserved
directories do not register capabilities. Unified JAX execution covers
noiseless, unitary statevector and density_matrix workloads; it does not imply
JAX dynamics support.

Before adding another framework implementation, verify its supported operations,
precision, batching, device placement, gradients and derivative order, noise,
shots and classical control against existing admission and execution contracts.
Keep unsupported combinations rejected, preserve explicit backend requests and
record the actual route through the existing plan/result evidence. Any support
expansion needs execution and rejection tests, including bridge ownership and
gradient behavior when Torch invokes JAX. Reuse the existing route and autograd
mechanisms rather than introducing another registry.

Review a migration as a whole before pushing: public signatures and exports;
old imports and serialization; replacement behavior through all consumers;
optional-dependency import isolation; numerical values and gradients; dtype,
device and RNG behavior; catalog rejection and route evidence; relocation
records; and accurate implementation documentation. The migration passes only
when these boundaries and its relevant scientific tests pass together.

## Verification workflow

Start with the public CPU workflow:

```python
import torch
import flagquantum as fq

options = fq.ExecutionOptions(backend="torch", device="cpu")
result = fq.run(fq.Circuit(2).h(0).cx(0, 1), options=options)
expected = torch.tensor([[1, 0, 0, 1]], dtype=torch.complex64) / 2**0.5
torch.testing.assert_close(result.statevector(), expected)
replay = fq.run(fq.ExecutionPlan.from_dict(result.plan.to_dict()))
torch.testing.assert_close(replay.statevector(), expected)
```

Run focused checks from the repository root:

```bash
python -m pytest tests/api_contract/test_simulation_routes.py tests/unit/test_tle_matrix_program.py tests/unit/test_flagtree_tle_provider.py -q
python tools/architecture/check_architecture.py
python tools/architecture/check_dependency_policy.py
```

The contract tests must work with or without installed accelerator runtimes.
They reject unsupported workloads before discovery and inject explicit missing
dependencies/devices when testing failures. A CPU substitute proves only the
boundary exercised, never accelerator execution.

For accelerator changes, run the corresponding explicit
[hardware lane](../../tests/gpu/SIMULATION_ROUTES.md). Missing prerequisites must
fail that lane. Compare result tensors with the physical device returned by
Compute, preserve the requested index, reject CPU resolution, and verify the
actual engine/compiler evidence. A logical flagos request need not have the
same spelling as a future vendor adapter's physical device. Never globally
alias flagos to CUDA.

Attach commit, selected route/device, full output, hardware identity and package
versions to the implementation PR. Record skipped, failed and unexecuted lanes
explicitly. Numerical and gradient correctness precede performance claims.
