# FlagQuantum API Reference

FlagQuantum exposes one curated Python interface:
`import flagquantum as fq`. Build a circuit, inspect its runtime plan, execute
it through a stable result contract, and train parameterized programs with
PyTorch.

Exact stable names are defined by
[`public_api_v1.json`](../public_api_v1.json), verified by executable contract
tests, and rendered in the
[stable API inventory](../generated/STABLE_API.md).

## API map

| Task | Primary interface | Result |
| --- | --- | --- |
| Save or inspect a recorded experiment | [`fq.save`, `fq.load`](EXPERIMENT_FILES.md) | Portable `.fqx` program and optional recorded numeric result |
| Draw or export a circuit | `Circuit.draw(format="text"/"mpl"/"latex")` | Text, Matplotlib figure/axes, or lazy LaTeX figure |
| Describe classical layers and shapes | `flagquantum.drawer.ClassicalLayer` | Immutable, batch-free shape declarations |
| Draw an explicit hybrid architecture | `flagquantum.drawer.draw_hybrid` | Shape checks, trainability, overview/detail panels and Notebook display |
| Build a program | `fq.Circuit` | Circuit backed by FlagQuantum IR |
| Reuse a program inside another | `Circuit.compose` | The receiving circuit, extended in place |
| Undo a program | `Circuit.adjoint` | A new circuit that inverts the block |
| Repeat a program | `Circuit.power` | A new circuit holding the program `k` times |
| Condition a program on added control qubits | `Circuit.control` | A wider new circuit whose block runs only when every control is set |
| Save or load OpenQASM text | `flagquantum.compiler.openqasm.emit_openqasm`, `fq.from_openqasm` | Imported program plus its measurement mapping |
| Optimize a program | `flagquantum.compiler.optimize` | `fq.CircuitIR` |
| Compile for a selected tool and target | `fq.compile` | `fq.CircuitIR` |
| Inspect execution | `fq.plan`, `Circuit.runtime_plan` | Explainable runtime plan |
| Execute locally or remotely | `fq.run` | `fq.ExecutionResult` |
| Sample an explicit terminal instrument | `flagquantum.runtime.sample_terminal` | `MeasurementResult` with observed outcome indices |
| Define a trainable quantum layer | `fq.Module` | PyTorch module |
| Train | `fq.train` | `fq.TrainingResult` |
| Prepare a reusable quantum natural-gradient plan | `flagquantum.algorithms.optimization.QNG` | Stateful pure-state QNG metric/direction with optional CUDA graph |
| Optimize parameters with QNG | `flagquantum.algorithms.optimization.QNGOptimizer` | Objective-driven parameter updates around a prepared `QNG` |
| Differentiate a program and report the method | `fq.gradient` | Derivative, method, exactness, step |
| Differentiate several outputs at once | `fq.jacobian`, `fq.jvp`, `fq.vjp` | Every partial derivative, or one directional product |
| Package for a target | `flagquantum.runtime.planner.deployment.create_deployment_package` | Sealed deployment package |

## Quantum natural gradient

A single Fubini-Study natural-gradient step is available as
`flagquantum.algorithms.optimization.quantum_natural_gradient(...)`; it
returns a `QuantumNaturalGradientResult`. For repeated calls with a fixed
shape on CUDA, construct the prepared plan once and reuse it:

```python
import flagquantum as fq
from flagquantum.algorithms.optimization import QNG

def ansatz(theta):
    return fq.Circuit(4).ry(0, theta[0]).cx(0, 1).ry(1, theta[1])

qng = QNG(ansatz, theta, use_cuda_graph=True)
result = qng.direction(theta, gradient)
```

For an objective-driven loop, wrap the prepared plan:

```python
from flagquantum.algorithms.optimization import QNGOptimizer

optimizer = QNGOptimizer(qng, lr=0.03)
theta = optimizer.step(objective, theta)
theta, cost = optimizer.step_and_cost(objective, theta)
result = optimizer.minimize(objective, theta, steps=100)
```

`QNG` derives the gate plan from the circuit, fuses Triton forward-tangent
kernels, and optionally caches a CUDA graph. `QNGOptimizer` differentiates the
objective, calls `QNG.direction`, and returns `parameters - lr * direction`;
it does not duplicate the QNG metric implementation. See
[the QNG Triton plan API note](../api-changes/FQ-QNG-TRITON-PLAN-20261226.md).

The prepared plan can also be passed to the existing staged optimizer as
`optimize_hybrid(..., qng_plan=qng)` or `run_hybrid_vqe(..., qng_plan=qng)`.
This reuses `QNG.metric` for `OptimizationStage(method="qng")` instead of the
state-function Jacobian fallback; it currently requires a single parameter
group and the stage `block_size` must match the plan.

## Build and execute

Run the complete CPU example with
`python -m examples.simulation.cpu_statevector`, or use the same stable interfaces directly:

```python
import flagquantum as fq

circuit = fq.Circuit(n_qubits=2).h(0).cx(0, 1)
options = fq.ExecutionOptions(method="auto", precision="complex64")
plan = fq.plan(circuit, options=options)
result = fq.run(plan)

print(plan.identity)
print(plan.summary()["recommended_mode"])
print(result.plan.identity)
print(result.state)
```

`n_qubits` is the preferred public name for circuit size. Positional
`Circuit(2)` and the legacy `nqubits=2` remain compatible; `n_wires=2` still
works as a deprecated alias that is removed in 0.4.0. Conflicting aliases fail
during construction.

Generated gate methods keep their concise positional form and also accept
semantic qubit keywords. For example, `h(0)` and `h(qubit=0)` are equivalent;
`cx(0, 1)` and `cx(control=0, target=1)` are equivalent. Symmetric two-qubit
gates use `qubit1=` and `qubit2=`, and the generic `Circuit.gate(name, qubits)`
names its operand list `qubits` like every other gate method. A FlagQuantum IR
payload keeps its key spelling because `IR_VERSION` is an exact-match pin: the
instruction operand list is still read and written as `Instruction.wires`.

`Circuit.compose(other, *, qubits=None, qubit_map=None)` continues a circuit with a
program that was built on its own qubits, rewriting every instruction onto the qubits
the caller names and returning the receiving circuit:

```python
block = fq.Circuit(2).h(0).cx(0, 1)
circuit = fq.Circuit(4).x(0).compose(block, qubits=(1, 2))
```

`other` accepts a `fq.Circuit` or a `fq.CircuitIR`. With neither `qubits` nor
`qubit_map` the placement is the identity. The map must name every qubit of `other`,
must not place two of them on one target, and must stay inside the receiving circuit;
a partial mapping is refused rather than completed by identity, because an identity
image would move a gate silently.

`Circuit.adjoint()` returns the circuit that undoes the one it is called on: the
instructions in reverse order, each replaced by the single gate that inverts it. The
rule belongs to the gate and is declared once in the operator schema, so a
self-inverse gate is kept as it is, an angle is negated, and `s`/`t`/`sx` become
`sdg`/`tdg`/`sxdg`:

```python
block = fq.Circuit(2).h(0).ry(0, 0.3).cx(0, 1)
inverse = block.adjoint()
[(item.name, item.params) for item in inverse.to_ir().instructions]
# [('cx', {}), ('ry', {'theta': -0.3}), ('h', {})]
```

The block being inverted is left usable, and the result carries the same qubit
count, batch size, device, and dtype. A gate recorded with its own matrix through
`Circuit.unitary(...)` is inverted through that matrix. An operation with no
unitary inverse — a noise channel, a mid-circuit measurement or reset, or a
classically conditioned gate — raises `flagquantum.errors.CapabilityError` naming
the operation instead of being dropped from the inverse.

`Circuit.power(k)` returns the circuit that applies the receiver's program `k`
times, for an integer `k`. The block being raised is left usable, and the result
carries the same qubit count, batch size, device, and dtype:

```python
block = fq.Circuit(2).rx(0, 0.3).cx(0, 1)
[(item.name, item.params) for item in block.power(2).to_ir().instructions]
# [('rx', {'theta': 0.3}), ('cx', {}), ('rx', {'theta': 0.3}), ('cx', {})]
```

The definition is the repetition, and it is exact for every instruction, so
`power` accepts a gate with no angle, a custom `Circuit.unitary(...)` operation,
and a noise channel. One rewrite shortens the common case: when the receiver is
exactly one instruction that declares exactly one parameter, `k` multiplies that
parameter instead of repeating the gate, and the emitted program is the same
operator with one instruction. Measured, 12 of the 35 registered opcodes take
that form; the other 23 repeat. `power(1)` copies the program rather than
multiplying by one, so a symbolic parameter or a trainable angle stays the same
object. `power(0)` is the empty program of the same shape, which keeps
`p.power(a).power(b) == p.power(a * b)` true at `a = 0`.

A negative exponent is `adjoint().power(-k)`, so `block.power(-1)` undoes the
block, and a noise channel under a negative exponent raises the same
`flagquantum.errors.CapabilityError` that `adjoint` raises. `k` must be an
integer: a fractional power is a matrix root, which the IR has no form for, so
`power(0.5)` raises `TypeError` rather than approximating. Requests that would
emit more than 4096 instructions are refused with `ValueError` naming the count.

`Circuit.control(n_controls, ctrl_qubits)` returns a new circuit in which the block runs
only when every one of the control qubits it adds is set:

```python
conditional = fq.Circuit(1).h(0).control(2, ctrl_qubits=(1, 2))
conditional.n_qubits
# 3
```

The controls are **added** rather than borrowed, so each label must lie outside the
receiver's own range, the result is a new circuit, and the receiver keeps its own width and
program. The controlled form belongs to the opcode and is declared once in the operator
schema, so a gate the registry already has in controlled form is used directly — `x` under
one control is `cx`, `swap` under one control is `cswap` — and every wider control is
emitted as an ancilla-free ladder of registered gates. A symbolic angle stays symbolic and
stays inside the autograd graph. The ladder is exact and it is deep: a `w`-qubit block under
`k` controls needs a ladder of level `k + w - 1`, which is exponential in that level, and a
request past `flagquantum.core.MAX_LADDER_LEVEL` is refused by name. A gate with no
controlled form — a noise channel, a mid-circuit measurement or reset, or a
classically conditioned gate — raises `flagquantum.errors.CapabilityError` naming the
operation rather than being approximated.

Together, the four members express the block-reuse idiom: a sub-program is placed where it
is needed, repeated `k` times where repetition is what is wanted, conditioned on the qubits
that decide whether it runs, and the same sub-program undone is placed after it.

`fq.run(...) -> fq.ExecutionResult` is the single recommended execution entry
point. `ExecutionOptions` owns backend-neutral execution configuration;
measurement requests and an optional `flagquantum.core.noise.NoiseModel` are semantic
program inputs. Unknown keywords fail before planning. `Circuit.run(...)` and
`fq.run(circuit, ...)` are equivalent.

For an inspectable and reproducible execution, pass the result of `fq.plan`
directly to `fq.run`. The supplied plan is validated and executed without
replanning or recompiling, and `result.plan is plan` holds in the same process.
Plan identity covers the canonical IR, resolved execution semantics, compiler
pipeline, required environment, and selected decision. JSON round trips verify
all fingerprints and the final SHA-256 identity before execution:

```python
text = plan.to_json()
restored = fq.ExecutionPlan.from_json(text)
result = fq.run(restored)
assert result.plan.identity == plan.identity
```

An existing plan is closed to semantic overrides: passing `options`,
`measurements`, or `noise_model` alongside it raises `TypeError`. Environment
or world-size incompatibility fails before kernel launch rather than silently
replanning or falling back. Provider submission and signed portability remain
the responsibility of `DeploymentPackage`.
`flagquantum.runtime.run_native`, `flagquantum.simulation.mps.run_mps`, and
`flagquantum.simulation.tensor_network.run_tensor_network` are advanced interfaces for callers
that explicitly need native backend result objects or backend-specific controls.

For remote execution, name the compiler and provider target explicitly:

```python
result = fq.run(
    circuit,
    compiler="qsteed",
    target="quafu:Baihua",
    # Optional ordered logical-to-physical mapping:
    # target_qubits=(17, 18),
    shots=1024,
    name="bell calibration",
)
counts = result.measurement("counts").value[0]
```

This path compiles, packages, submits, and waits for the remote result without
changing the stable `fq.ExecutionResult` return type. It never selects or
substitutes a compiler or provider implicitly. Use `fq.compile` to inspect the
compiled IR, and `create_deployment_package` when the sealed artifact must be
persisted, signed, or submitted later.

`name` is optional. Omitting it uses the deployment default; an explicitly
provided name is trimmed and must not be empty. The provider-assigned task ID
remains independent of this display name.

`target_qubits` is also optional. When omitted, the selected compiler chooses a
physical subgraph. When provided, its order maps logical qubits to physical
qubits and compilation fails unless the current target snapshot proves that
the selection is valid and connected. An explicit mapping is never silently
replaced.

One Pauli expectation can use the same remote entry point:

```python
energy = fq.run(
    circuit,
    outputs=fq.expectation(0.5 * (fq.X(0) @ fq.X(1)) + fq.Z(0)),
    compiler="qsteed",
    target="quafu:Baihua",
    shots=4096,
).expectation()
```

The circuit is compiled once, then qubit-wise-commuting terms are measured in
separate sealed jobs without changing the selected physical-qubit mapping.
`shots` applies to each measurement group. The measurement statistics report
the estimator standard error, group count, per-group shots, and total shots;
provenance records every provider task and deployment identity. Mixed outputs
and unsupported remote outputs fail before compilation or submission.

## OpenQASM interchange

One program can be written as text and read back:

```python
import flagquantum as fq
from flagquantum.compiler.openqasm import emit_openqasm

text = emit_openqasm(fq.Circuit(2).h(0).cx(0, 1))
program = fq.from_openqasm(text)
```

`emit_openqasm` writes OpenQASM 2 or 3 through `version=`. `fq.from_openqasm`
reads the canonical subset that emitter writes and refuses everything else with
an `OpenQASMImportError` whose `issue_code` names the reason, so nothing is
imported approximately. Import does not execute the program.

The result reports what was read: `instructions` in source order,
`measurement_qubits` as the qubit behind each classical bit, the declared
`version`, and the `source` text. It is not a bare `fq.Circuit`, because a
`Circuit` cannot carry the terminal measurement that defines that mapping. Call
`to_circuit()` for the ordinary sampling path, `to_ir()` when the measurement
mapping must be preserved, or `to_openqasm()` to get the canonical text back:

```python
counts = fq.run(program.to_circuit(), outputs=fq.counts(), shots=256).counts[0]
```

Import accepts one quantum register and one classical register, requires bound
numeric parameters, refuses `barrier` and `reset`, and requires the measurement
block to be terminal. It reads `U` as `u3`, because OpenQASM 3 has no two-angle
gate, and accepts `pow(-1) @ sx` as the one inverse the emitter writes.

## Optimize a program

Compiler optimization is an expert-facing, target-independent transformation:

```python
import flagquantum.compiler as compiler

optimized_ir = compiler.optimize(circuit)
result = fq.run(optimized_ir, options=options)
```

`optimize` returns a new `CircuitIR`, leaves the input unchanged, and applies
canonical rewrites to a fixed point. Use `compiler.compile` when a concrete
target topology or target-aware lowering is required. The complete executable
example is `python -m examples.circuits.compiler.compiler_optimize`.

`optimize(program, optimization_level=...)` and `compile(program,
optimization_level=...)` select how much of the pass library runs: `0` returns
the program unchanged, `1` cancels and merges without commuting across a gate, and
`2` -- the default, and the behaviour of every release before the parameter
existed -- additionally removes diagonal gates before a measurement and merges
rotations across a proven commuting gap. Level `3` is declared and reserved and
raises `CompilationError`: the unitary-synthesis stage it would add needs a target
basis to rewrite into, and `optimize` is target-independent. Target-aware unitary
synthesis is the separate entry point
`flagquantum.compiler.lowering.native_gate_legalization.legalize_native_gates(program,
snapshot=...)`. Any other value is refused the same way. The level that ran is
recorded in `optimized_ir.metadata["optimization"]`.

For target-aware compilation, provide an explicit coupling map:

```python
coupling = compiler.CouplingMap.line(circuit.n_qubits)
compiled_ir = compiler.compile(
    circuit,
    coupling_map=coupling,
    routing_strategy="auto",
)
```

The compiler emits only topology-valid two-qubit operations and records its
routing decision in `compiled_ir.metadata["routing"]`. It does not select or
invoke an execution backend. Run the complete example with
`python -m examples.circuits.compiler.target_aware_compilation`.

A `CouplingMap` states which qubit pairs a device couples, so the route the
compiler takes is the shortest one and its price is a SWAP count. A device that
has been calibrated states something more, and `LinkErrorRates` is how a caller
hands that over: the same couplings with one measured two-qubit error probability
per link.

```python
device = compiler.LinkErrorRates(
    compiler.CouplingMap.line(circuit.n_qubits),
    {(0, 1): 0.02, (1, 2): 0.001},
)
compiled_ir = compiler.compile(circuit, coupling_map=device)
faults = compiled_ir.metadata["routing"]["expected_link_faults"]
```

The route is then the one with the fewest expected fault events rather than the
fewest hops, so a longer route over clean links can be chosen, and both
`compile(..., coupling_map=...)` and `route_to_topology(...)` accept the
calibrated device. `expected_link_faults` reports what the emitted program pays
and is `None` on a device that states only its couplings, so a caller who passes a
`CouplingMap` gets the plan it got before. A strategy that chooses its routes by
hop count cannot read a calibration, so naming `sabre` or `sabre_layout` for a
calibrated device is refused rather than silently answered without it. Run the
complete example with `python -m examples.circuits.compiler.weighted_routing`.

## Train with PyTorch

Execution and training are intentionally separate. A complete trainable program
looks like ordinary PyTorch code:

```python
import flagquantum as fq
import torch

def build_circuit(parameters, inputs=None):
    return (
        fq.Circuit(n_qubits=2)
        .ry(0, theta=parameters[0])
        .cx(0, 1)
        .ry(1, theta=parameters[1])
    )

module = fq.Module(
    build_circuit,
    n_parameters=2,
    policy=fq.RuntimePolicy(observable_qubits=(1,)),
)
optimizer = torch.optim.Adam(module.parameters(), lr=0.01)

training = fq.train(
    module,
    optimizer=optimizer,
    objective=lambda value: value.mean(),
    steps=100,
)

print(training.losses[-1])
```

`module(inputs)` and `module.forward(inputs)` always return an autograd-compatible
Tensor. Use `module.execute(inputs)` when the caller needs an
`ExecutionResult`, provenance, runtime diagnostics, or explicit backend
compatibility information. `fq.run` accepts Circuit, IR, or ExecutionPlan—not
Module—and never updates parameters.

`fq.train` is intentionally a minimal, caller-owned PyTorch optimizer loop. It
performs `zero_grad`, `backward`, and `step`, then returns `fq.TrainingResult`.
Without logging or a callback, loss history is transferred from the execution
device only once, after the optimizer loop. Observing a loss through logging or
a callback requires host synchronization for that step.
Checkpoint and resume belong to `Module.save_checkpoint()` and
`Module.load_checkpoint()` or to an application-owned training loop; they are
not hidden options of `fq.train`. Training lifecycle types such as
`PrecisionPolicy`, `SeedContract`, and checkpoint errors live in the stable
`flagquantum.training` namespace. Distributed training remains explicitly
experimental under `flagquantum.experimental.distributed`.

For supported captured builders, Module checkpoints use a v2 workload identity
based on the symbolic circuit, its binding operations, and fixed constants.
Dynamic inputs and parameter values may differ when preparing the restore target.
Execute input-dependent targets with representative inputs before loading. V2
requires matching Torch builds for the binding encoding. Other builders still
write v1, and existing v1 files keep their original validation, which can reject
dynamic angles with detached gradients. The checkpoint's `ir_hash` records the
exact circuit consumed by the saved execution.

`ExecutionResult.require_value()` returns the Module value or fails clearly.
`ExecutionResult.diagnostics()` returns a versioned envelope containing
`metrics`, `provenance`, `runtime`, and `compatibility`; keys inside those four
sections may grow compatibly. `TrainingResult.final_loss` and its versioned
`summary()` provide stable training output access.

The [examples index](../../examples/README.md) provides runnable statevector,
MPS, JAX, distributed, and deployment workflows.

## Differentiate a program

`fq.train` covers a training loop. When the derivative itself is the question,
`fq.gradient` takes the same program and parameter tensor and reports both the
derivative and how it was obtained:

```python
import flagquantum as fq
import torch

def build_circuit(parameters):
    return fq.Circuit(1).ry(0, theta=parameters[0])

def loss(circuit):
    return fq.run(circuit, outputs=fq.expectation(fq.Z(0))).expectations[0]

parameters = torch.tensor([0.3], dtype=torch.float64)
result = fq.gradient(build_circuit, parameters, loss)
```

`result.gradient` is detached, so it can be fed to an optimizer or a report
without extending the autograd tape. `result.method` names the route that ran,
`result.exact` says whether that route is exact or a declared approximation, and
`result.step` records the displacement an approximation actually used.

Accepted `method` values are `"auto"`, `"autograd"`, `"parameter_shift"`,
`"finite_difference"`, and `"spsa"`. `"auto"` measures the program instead of
declaring a route: it probes for an autograd graph, and only falls back to the
shift rule or to a numerical difference when there is none. A program that
cannot use a route is not silently rerouted, so read `result.method` rather than
assuming the route that was requested.

`"autograd"` and `"parameter_shift"` are exact. `"finite_difference"` and
`"spsa"` are approximations that need a positive finite `step`; `"spsa"` also
takes `directions` and `generator` and is the only method that does. Passing
`step` to an exact method is refused rather than ignored.

For a callable program, requesting `method="adjoint"` raises `CapabilityError`.
For a named static CPU circuit, use `fq.gradient(circuit, parameters, observable)`.
Provide one finite real value per name in `circuit.parameter_names` order,
in circuit precision. Use a single process, batch size one, default initial
state and no classical control. See the [adjoint guide](../guides/ADJOINT_EXPECTATION.md).

Use `method="adjoint"` to require a reversible sweep or `method="autograd"`
for direct differentiation. The default tries the sweep first. An unsupported
gate or observable profile selects autograd and sets `fallback_reason`.
Only a completed sweep returns `evidence`, which reports `backward_status`
as `completed` and `checkpoint_policy.strategy` as `reversible_adjoint`.
Both new fields default to `None`.

Differentiation needs an expectation value, which the stabilizer mode cannot
serve. `"statevector"`, `"mps"`, and `"tensor_network"` all work and agree,
because the mode selects how amplitudes are stored and not what the derivative
is:

```python
def loss_in(mode):
    def loss(circuit):
        result = fq.run(
            circuit,
            options=fq.ExecutionOptions(method=mode),
            outputs=fq.expectation(fq.Z(0)),
        )
        return result.expectations[0]

    return loss

assert torch.allclose(
    fq.gradient(build_circuit, parameters, loss_in("mps")).gradient,
    fq.gradient(build_circuit, parameters, loss_in("statevector")).gradient,
)
```

### Differentiate several outputs at once

`fq.gradient` needs one scalar. A program returning a probability vector or one
expectation value per qubit has no single scalar gradient, so three entry points
answer for the whole vector instead:

```python
def two_expectations(parameters):
    result = fq.run(
        build_circuit(parameters),
        outputs=[fq.expectation(fq.Z(0)), fq.expectation(fq.Z(1))],
    )
    return torch.stack(list(result.expectations))

jacobian = fq.jacobian(two_expectations, parameters)
value, forward = fq.jvp(two_expectations, parameters, tangent)
reverse = fq.vjp(two_expectations, parameters, cotangent)
```

`fq.jacobian` returns every partial derivative, shaped
`(*program_output.shape, *parameters.shape)`. `fq.jvp` applies that derivative to
a parameter direction, returning `J @ tangent` shaped like the output, and
`fq.vjp` applies it to an output direction, returning `cotangent @ J` shaped like
the parameters. The two products are adjoint -- `<Jv, c>` equals `<v, J^T c>`,
which is the identity a training step relies on when a scalar objective is
assembled from several measured values. `fq.jvp` runs one forward-mode pass
(PyTorch dual tensors, `jax.jvp` for the JAX backend, or Triton kernel tangents
on the Triton backend) whatever the output size; `fq.vjp` costs one backward
sweep whatever the parameter count; `fq.jacobian` costs one per output element.

A direction must be shaped exactly like the tensor it is paired with. A tangent
that merely broadcasts to the parameter shape is refused, because broadcasting
would differentiate along a different parameterization and the result would look
right for the wrong reason.

None of the three takes a `method`. There is no shift rule for a vector output
and no displacement to read off a result, so all three are autograd-only, and a
program whose output carries no PyTorch graph is refused rather than answered
with a zero derivative. `fq.jvp` uses PyTorch forward AD on the PyTorch routes,
dispatches the JAX backend to `jax.jvp`, and uses Triton kernel tangents on the
Triton CUDA statevector and tensor-network routes; it is refused with
`CapabilityError` where a program or executor cannot propagate forward tangents.
A complex program output is refused too: no entry point here defines a Wirtinger
convention, so rather than guess one, take a real value such as an expectation.
The derivative results are detached and carry the dtype and device of
`parameters`; the `fq.jvp` value half is the detached program output in its own
dtype and device. A second derivative needs an explicit route rather than a nest
of these calls.

## Optimize without a gradient

When the objective is a sampled measurement — or any callable whose only accessible
value is a scalar — there is no autograd graph to differentiate and no exact
gradient to hand a PyTorch optimizer.
`flagquantum.algorithms.SPSAOptimizer` minimizes such an objective from two
evaluations per step, whatever the parameter count:

```python
import torch
import flagquantum as fq
from flagquantum import algorithms as fqa

def sampled_energy(values):
    circuit = fq.Circuit(2, dtype=torch.complex128)
    circuit = circuit.ry(0, values[0]).ry(1, values[1]).cx(0, 1)
    outputs = fq.expectation(fq.Z(0) + fq.Z(1))
    return -fq.run(circuit, outputs=outputs).expectation().sum()

optimizer = fqa.SPSAOptimizer(
    maxiter=120,
    perturbation=0.25,
    generator=torch.Generator().manual_seed(13),
)
values = torch.full((2,), 0.4, dtype=torch.float64)
for _ in range(120):
    values = optimizer.step(sampled_energy, values)
```

The objective is a plain callable, not an `fq.Module`, and the optimizer never
inspects it. `step(objective, parameters)` applies one update,
`step_and_cost(objective, parameters)` also returns the cost read at the
pre-update parameters, and `estimate_gradient(objective, parameters)` returns the
estimate without advancing. `optimizer.evaluations` reports the objective calls
spent.

`*_exponent` parameters keep Spall's names for what they control:
`parameter_gain_exponent` is the published `alpha` (`0.602` by default),
`perturbation_exponent` is `gamma` (`0.101`), `perturbation` is `c`,
`stability` is `A`, and `parameter_gain` is `a`. Passing `maxiter` alone derives
`stability` and a `parameter_gain` whose first step is `0.05`.

**The estimate is biased, so it is not a gradient.** The update it produces is an
approximation of a gradient step, and an objective with an exact gradient is
cheaper and more accurate through autograd or parameter shift. The reason to use
this unit is the cost: two evaluations per step instead of `2 * n`. The
perturbation comes from the `torch.Generator` the caller passes, so a seeded run
replays; without one, the draw is not reproducible from the call site. Every
refusal — a missing gain sequence, a non-positive perturbation, an objective that
returns anything but one finite scalar, or an objective that writes into the
tensor it is handed — is a `flagquantum.errors.ValidationError` raised before the
objective runs. `SPSAOptimizer` lives in `flagquantum.algorithms` and carries no
root-level `fq.` name.

## Errors

Catch stable lifecycle categories from `flagquantum.errors`:

```python
import flagquantum.errors as fqe

try:
    result = fq.run(fq.plan(circuit, options=options))
except fqe.ValidationError:
    ...  # invalid semantic input
except fqe.PlanningError:
    ...  # stale, tampered, or incompatible plan
except fqe.CapabilityError:
    ...  # requested capability is unavailable
except fqe.ExecutionError:
    ...  # execution or training failure
```

All categories inherit `FlagQuantumError` and their compatible Python built-in
exception (`ValueError`, `RuntimeError`, or `NotImplementedError`). Wrong Python
types and unknown keyword arguments continue to raise `TypeError`. Existing
specific errors such as `IRValidationError`, `IRSerializationError`, and
`flagquantum.training.TrainingStateError` remain available and now belong to
the corresponding stable category.

## Measurements

Describe mathematical observables with `fq.X`, `fq.Y`, and `fq.Z`, then request
named outputs from `fq.plan` or `fq.run`. Pauli products use `@`; Hamiltonian
sums and real coefficients use ordinary arithmetic.

```python
outputs = (
    fq.expectation(fq.Z(0) + fq.Z(1), name="magnetization"),
    fq.expectation(fq.X(0) @ fq.Z(1), name="correlation"),
    fq.samples(qubits=(0, 1)),
)
plan = fq.plan(
    circuit,
    outputs=outputs,
    options=fq.ExecutionOptions(shots=1024, seed=7),
)
result = fq.run(plan)

z_sum = result.expectation("magnetization")
xz_value = result.expectation("correlation")
bit_samples = result.require_samples()
```

The public output factories are `expectation`, `probabilities`, `samples`, and
`counts`. Sampling and counts accept computational-basis qubits or one
unweighted Pauli product, such as `fq.samples(fq.X(0) @ fq.Y(1))`, and require a
positive shot count. Use `result.expectation()`, `result.expectations`,
`result.probabilities`, `result.samples`, and `result.counts` for the ordinary
typed result path. Unsupported output kinds and missing shot counts fail before
execution.

For finite-dimensional CPU dynamics, the same `fq.expectation` factory accepts
a full-space dense tensor. Pass it through `flagquantum.runtime.evolution.plan/run` with
the existing `dimensions=` or `basis_labels=` declaration. Numeric shape,
finiteness and Hermiticity are checked by the existing dynamics normalizer;
live plans copy matrix values without detaching gradients. Circuit/remote
outputs refuse this form before execution or submission. See
[`examples/simulation/matrix_expectation_dynamics.py`](../../examples/simulation/matrix_expectation_dynamics.py).
`Observable` itself remains the Pauli algebra; samples/counts do not accept
matrix operators. No result field or plan schema is added.

Use `result.measurement(index_or_name)` for a specific request,
`result.statevector()` for a required statevector, and `result.native()` only
when intentionally depending on an unstable backend-native object. Backend
attributes are not implicitly forwarded through `ExecutionResult`.

The same output requests work on a resident Jiuding compute target. Sampling
and count reduction execute without returning the full statevector:

```python
result = fq.run(
    circuit,
    target="jiuding:gpu",
    outputs=(fq.samples(qubits=(0, 1)), fq.counts(qubits=(0, 1))),
    shots=1024,
)

bit_samples = result.require_samples()
outcome_counts = result.counts
```

Set `JIUDING_WORKSPACE` when calling from outside the workspace. Inspect
`result.runtime` and `result.provenance` for the selected device, result
transfer, counts aggregation, and CPU-fallback evidence.

### Terminal Kraus instruments

`flagquantum.runtime.sample_terminal(density_matrix, instrument, *, shots, seed=None)`
returns the existing MeasurementResult for a complete, ordered Kraus instrument.
The explicit matrix coordinates may describe atoms, finite Fock levels or other
finite systems; no qubit width is inferred.

```python
import torch
from flagquantum.runtime import sample_terminal

rho = torch.diag(torch.tensor([0.6, 0.3, 0.1], dtype=torch.complex128))
levels = torch.eye(3, dtype=rho.dtype)
instrument = {str(n): (torch.diag(levels[n]),) for n in range(3)}
result = sample_terminal(rho, instrument, shots=1000, seed=7)
print(result.metadata["outcome_labels"])  # ['0', '1', '2']
print(result.value.shape)  # torch.Size([1000])
```

State and Kraus matrices must be CPU complex64/complex128 strided tensors,
without gradients. A state has shape (D,D) or (B,D,D), with positive D and B.
Outcome indices are CPU int64, shaped (shots,) or (B,shots); B=1 is retained.
Labels preserve mapping order and their original spelling. All Kraus effects
must sum to identity; missing outcomes are refused instead of postselected.
Invalid types raise TypeError, invalid numeric requests raise ValidationError,
and device/gradient/dense-byte-ceiling refusals raise CapabilityError before
sampling. The existing dense ceiling bounds input, Kraus, branch-probability and
sample numeric storage, rather than total process RSS.

The result has kind "sample", empty qubits and statistics, with metadata keys
outcome_labels, probabilities, probability_correction and terminal_instrument.
Probabilities retain original checked branch weights; only roundoff-sized
negatives and near-one normalization are corrected for the draw. Captured Kraus
values survive later caller mutation. Metadata is not made recursively immutable
or promoted to a standalone replay request. A private CPU generator records its
effective seed without changing global Torch RNG. Replay requires identical
numeric inputs, labels, effective seed, Torch version and CPU runtime.

Use analytic probabilities/expectations for training. This primitive returns
observed outcomes, rather than conditional states, hidden loss truth, detector
events or feedback. Ordinary Lindblad shots/seed refusals and plan/IR schemas
are unchanged. Run
[`examples.simulation.terminal_instrument_sampling`](../../examples/simulation/terminal_instrument_sampling.py)
for presence and finite-Fock QND examples; the
[approved contract](../development/API_CHANGE_PROPOSAL_083_TERMINAL_INSTRUMENT_SAMPLING.md)
specifies the physical, rounding and failure boundaries.

## Noise

Stable noisy execution accepts a `flagquantum.core.noise.NoiseModel` during planning:

```python
from flagquantum.core.noise import NoiseModel
from flagquantum.core.operators.channels import bit_flip_channel

noise = NoiseModel().add("x", bit_flip_channel(0.01))
plan = fq.plan(circuit, noise_model=noise)
restored = fq.ExecutionPlan.from_json(plan.to_json())
result = fq.run(restored)
```

The versioned model payload and its SHA-256 identity are verified as part of
the plan. The first public alpha candidate supports stable noisy planning for
`method="auto"` and `method="density_matrix"`; unsupported mode combinations fail
during planning.

`probabilities` computes an exact joint marginal over the requested qubits.
A statevector or density-matrix result reduces the distribution it already
carries — the squared amplitudes or the diagonal — over the complement of those
qubits, which is one sum over `2**n_qubits` values, and the surviving axes are
returned in the order the request named them. A marginal whose total is not one
is normalised, so a dense result that was handed in unnormalised still returns a
distribution. An MPS or tensor-network result keeps the parity route, because
reading a distribution out of one means materialising a dense state it exists to
avoid; so does a target that exposes only `expectation_ps`, which recovers the
marginal from `2**len(qubits)` Pauli-Z contractions. The default limit of eight
qubits bounds the marginal width itself; the `max_marginal_wires` key on a
measurement request raises it, and it keeps its spelling because it crosses a
request boundary that moves only with a request-schema version.

Core IR measurement nodes remain available to Runtime implementers for advanced
capabilities such as bounded postselection, but are intentionally absent from
the root user API.

## Local adjoint Hamiltonian gradients

For batch-size-one statevector circuits with real, constant-coefficient Z and
ZZ terms, `Hamiltonian.expectation` exposes a memory-bounded adjoint path:

```python
import torch
import flagquantum as fq
from flagquantum import algorithms as fqa

theta = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
circuit = fq.Circuit(3, dtype=torch.complex128).ry(0, theta).cx(0, 1)
hamiltonian = fqa.Hamiltonian((
    fqa.pauli_term(0.7, "ZZ", (0, 1)),
    fqa.pauli_term(0.2, "Z", (2,)),
))

energy = hamiltonian.expectation(circuit, differentiation="adjoint")
energy.backward()
```

The default remains `differentiation="autograd"`. Adjoint mode rejects X/Y
terms, trainable or complex coefficients, and batched circuits instead of
silently falling back to a different differentiation algorithm.

## Hardware Pauli measurements

Use `create_pauli_measurement_plan` to measure a Hamiltonian containing X, Y,
and Z terms on shot-based hardware. It greedily groups qubit-wise-commuting
terms, appends the required basis rotations, and creates one sealed deployment
package per group:

```python
from flagquantum.runtime.planner.deployment import create_pauli_measurement_plan

plan = create_pauli_measurement_plan(
    circuit,
    hamiltonian,
    backend=backend,
    shots=4096,
)

results = tuple(provider.run(package) for package in plan.packages)
energy = plan.expectation(tuple(result.counts for result in results))
```

X measurements append H; Y measurements append RZ(-pi/2) followed by H.
Aggregation validates the number of groups, shot totals, bitstring widths, and
real Hamiltonian coefficients before producing an expectation value. Each
package records its group index, term indices, basis, routing evidence, and
sealed deployment identity.

### Dynamic backend assessment

Backend assessment is public as an experimental, read-only preflight. Provider
deployment packaging and submission remain internal qualification workflows.

```python
report = fq.experimental.dynamic.assess_dynamic_backend(
    circuit,
    backend,
)
assert not report.compatible
assert "dynamic_capability_fact_missing:mid_circuit_measurement" in report.blockers
```

Assessment uses the same device-scoped requirement/snapshot matcher as stable
remote `fq.run(...)`. Coarse profile fields such as
`supports_dynamic_circuits=True` remain useful package diagnostics but are not
admission evidence. Until a provider supplies a detailed snapshot, assessment
and stable remote execution return the same fail-closed capability blockers.

The Amazon Braket IQM integration has been validated locally through the real
SDK serializer and mocked task contract only; no real IQM QPU execution is
claimed.

### Provider-neutral dynamic conformance

Backend conformance vectors are repository verification assets rather than SDK
API. They cover active reset, conditional execution, repeated measurement of a
collapsed qubit, and qubit reuse after reset. Maintainers can run the local suite
with `pytest tests/test_dynamic_conformance.py`; the Qiskit lane additionally
requires `pip install -e '.[qiskit]'`. User code should call
`fq.experimental.dynamic.assess_dynamic_backend(...)` for preflight checks.
`DynamicExecutionResult` exposes `final_samples`, `classical_register`,
`mid_circuit_measurements`, availability metadata, and
`to_execution_result()` for projection into the canonical result contract.
Local trajectory results also expose a `statistics` mapping with trajectory,
measurement, reset, conditional-branch, observed-branch and elapsed-time
counters. The same mapping is retained as `runtime["dynamic_statistics"]` by
the canonical projection. `run_dynamic(..., strategy="auto")` uses batched
statevector trajectories for eligible workloads of at least 32 shots and
falls back to the reference trajectory path when batching would exceed
`max_batched_bytes` (256 MiB by default) or the input is already batched.
Callers may explicitly request `strategy="trajectory"` or `"batched"`.
`statistics["gate_execution_strategy"]` records the selected path for
benchmark attribution.
The Qiskit path also validates a full `DynamicCircuit → OpenQASM 3 → Qiskit →
Aer` round trip and statistical agreement for random measurement branches.

Use the development microbenchmark to measure shot and mid-circuit-measurement
scaling locally. Add `--backend qiskit_aer` after installing the optional
Qiskit dependencies for a same-workload comparison:

```bash
python benchmarks/dynamic_trajectory.py \
  --shots 100 1000 --mid-circuit-measurements 1 2 4 \
  --json-output artifacts/benchmarks/smoke/dynamic-trajectory.json
```

Use `--flagquantum-strategy trajectory` and `batched` in separate runs for a
direct reference-versus-vectorized comparison.

This payload is development evidence only and does not support scalability or
provider-performance claims.

Optional integration suites can be selected independently:

```bash
pytest -m qiskit
pytest -m pennylane
pytest -m braket
```

### Dynamic circuit construction and local execution

The stable construction API and the first noiseless, single-process execution
slice share the ordinary planning and execution entries:

```python
from flagquantum.dynamic import DynamicCircuit

circuit = DynamicCircuit(2)
circuit.h(0)
circuit.measure(0, classical_bit=0)
circuit.conditional("x", 1, classical_bit=0)

options = fq.ExecutionOptions(shots=128, seed=7)
plan = fq.plan(circuit, options=options)
result = fq.run(plan)

assert isinstance(result, fq.ExecutionResult)
assert result.plan.identity == plan.identity
assert result.samples.shape == (128, 2)
```

A condition is either one conjunction of classical-bit tests, stated with
`classical_bit` or `conditions`, or a disjunction of at least two conjunctions,
stated with `any_of`. The three spellings are alternatives: stating more than one
is refused rather than resolved by a precedence rule, and a disjunction whose
clauses are repeated or contain one another is refused because no trajectory
reaches the unreachable clause. The clauses are the general form, so the gate can
run on any boolean function of the measured bits:

```python
either = (
    DynamicCircuit(3)
    .ry(0, theta=0.7)
    .ry(1, theta=1.1)
    .measure(0, classical_bit=0)
    .measure(1, classical_bit=1)
    .conditional("x", 2, any_of=({0: 1}, {1: 1}))
)
```

The OpenQASM 3 export writes one `&&` chain for one clause and an `||` chain of
them for several, and the local trajectory path, `DynamicCircuit.density_matrix`,
and the OpenQASM 3 export all evaluate the same disjunction. The one-bit provider
condition forms are narrower and refuse it by name: the Braket IQM lowering raises
`braket_iqm_disjunctive_conditions_are_unsupported` and the Qiskit export reports
`unsupported_disjunctive_condition` rather than emitting the gate unconditionally.
A conditioned `measure` or `reset` is refused as well, because those operations
project a qubit and write or discard a classical outcome rather than apply a
matrix.

Every condition may read only a classical bit written by an earlier
`measure`. The builder checks this def-use rule immediately and raises
`flagquantum.errors.ValidationError`; stable planning repeats the check for a
program reconstructed directly from IR. Distributed statevector execution does
not yet carry classical feedback and therefore raises `CapabilityError` with the
blocker `dynamic_conditional_execution_unsupported` instead of silently dropping
the condition. `fq.run(circuit, shots=...)`, `fq.run(circuit, options=...)`, and
`fq.run(fq.plan(circuit, options=...))` all reach the same local trajectory path.

`DynamicCircuit` and its CircuitIR encoding are stable under
`contracts/dynamic-circuit-v1.json`. Stable local execution returns the canonical
`fq.ExecutionResult`; the native `run_dynamic` result, noisy dynamic execution,
backend assessment, routing, dialect export, deployment, and provider adapters
remain experimental or internal. Custom initial states are refused because
ExecutionPlan v1 does not serialize them. Provider-native state and diagnostic
fields are not part of the stable result contract.

### Prepared measurement sampling

`circuit.compile_sampler(seed=7)` prepares one CPU Clifford sampler. With
Stim 1.16.0 available, the returned handle supports `sample(shots)`,
`sample(shots, bit_packed=True)`, and
`sample_write(shots, filepath=path, format="b8")`. The result columns
follow explicit measurements in circuit order, including repeated writes
to the same classical slot. `sample_write` requires a fresh local path.
See the [sampler example](../../examples/qec/compiled_measurement_sampler.py).

### Terminal measurements on the static Quafu route

A `DynamicCircuit` whose only dynamic operations are one final measurement of
every qubit can use the existing static Quafu service-compilation path:

```python
from flagquantum.dynamic import DynamicCircuit

circuit = DynamicCircuit(2).h(0).cx(0, 1)
circuit.measure(1, classical_bit=0)
circuit.measure(0, classical_bit=1)

result = fq.run(circuit, target="quafu:Baihua", shots=1024)
assert result.counts is not None
```

FlagQuantum removes the terminal measurement suffix before static submission
and projects returned counts into the declared classical-bit order. This is a
static semantic equivalence, not remote dynamic execution. V1 requires a
bijective full-register measurement and `counts`; partial or repeated
measurement, sparse classical registers, samples, expectations, reset,
conditions, mid-circuit measurement, and `compiler="qsteed"` remain fail closed.

### Interoperability adapter contract

External framework adapters implement one candidate-stable, framework-neutral
protocol under `flagquantum.ecosystem`. The default registry stores import-safe
descriptors and loads an adapter implementation only when requested:

```python
from flagquantum.ecosystem import available_adapters, get_adapter

assert available_adapters() == ("braket", "cirq", "cudaq", "pennylane", "qiskit")
adapter = get_adapter("qiskit")
result = adapter.import_program(external_circuit)
flagquantum_ir = result.ir
```

`InteropConversionIssue`, `InteropConversionReport`, `InteropImportResult`,
and `InteropExportResult` define the common diagnostics boundary. Registries
are immutable: adding a descriptor returns a new registry and cannot alter the
process-wide default. Resolving the Qiskit descriptor imports no Qiskit module;
the external dependency is loaded only when conversion is requested. Adapter
API mismatches and registered/loaded identity mismatches fail before use.
`InteropRegistry.to_dict()` provides a machine-readable inventory for tooling
and review without probing or importing dependencies. The default registry
instance and each Braket/Cirq/CUDA-Q/Qiskit/PennyLane adapter remain
experimental implementation details; they are not part of the candidate-stable
export list.

### Evidence-based simulator advice

The experimental advisor ranks explicit local simulator choices only when a
checked-in comparison row matches the requested circuit, workload, and
environment:

```python
from flagquantum_benchmarks.simulator_compare import build_workload
from flagquantum.ecosystem.simulators import recommend

decision = recommend(build_workload(n_qubits=22, layers=2))
if decision.status == "recommended":
    print(decision.recommended_engine)
```

`SimulatorRecommendation` exposes the measured candidates, timing ratios,
stability and availability exclusions, canonical circuit hash, workload
fingerprint, manifest and evidence sources, checksums, and limitations. It
does not execute by default, change `fq.run`, automatically route, or fall back.
A different circuit with the same width and gate count, an unmeasured workload
or CPU environment, or an ineligible dependency set returns a structured
`insufficient_evidence` decision. Applications can explicitly set
`calibration_budget_seconds` to run the exact unknown circuit on installed
bridges, verify statevector equality, rank stable live medians, and cache that
decision for the current process. Profile-only `recommend(n_qubits=22)` queries
remain available for table inspection but are explicitly not circuit-bound. See
[Evidence-based simulator advisor](../guides/SIMULATOR_ADVISOR.md) for the
initial ARM64 evidence scope and conservative native tie policy.

### PennyLane QuantumScript interoperability

PennyLane is an optional control-plane adapter and is never a FlagQuantum
runtime dependency. On Python 3.11 or newer, install it with
`pip install 'flagquantum[pennylane]'` and convert only at the immutable
`QuantumScript` boundary:

```python
from flagquantum.ecosystem.pennylane import from_pennylane, to_pennylane

ir = from_pennylane(quantum_script)
round_trip = to_pennylane(ir)
```

The v1 conversion adapter is intentionally static and complex128-first. It
supports the gate map recorded in `contracts/pennylane-interop-contract.toml`,
bound real scalar parameters, and contiguous integer qubits. QNodes, embedded
shots and measurement processes, autograd bridges, and symbolic parameters
remain out of scope and fail closed. Nonstandard qubit labels can only be
flattened with an explicit `allow_lossy=True` report. PennyLane objects do not
cross into the compiler, PyTorch runtime, Torch-FL, CUDA, vendor accelerator,
or QPU layers.

To execute a supported FlagQuantum circuit explicitly on local PennyLane
`lightning.qubit`, use the same result expressions as native execution:

```python
import flagquantum as fq
from flagquantum.ecosystem.pennylane import run

circuit = fq.Circuit(2).h(0).cx(0, 1)
options = fq.ExecutionOptions(shots=1_000, seed=7)
state = run(circuit)
counts = run(circuit, outputs=fq.counts(), options=options)
```

This explicit bridge returns a FlagQuantum `ExecutionResult`; it does not alter
the default `fq.run` route or fall back to another PennyLane device. See
[Explicit PennyLane Lightning execution](../guides/PENNYLANE_LIGHTNING_EXECUTION.md)
for its support boundary and provenance contract.

Adapter authors use `InteropRoundTripCase`, `InteropRejectionCase`, and
`run_adapter_conformance()` to apply the same framework-neutral identity,
lossless round-trip, fail-closed, and explicit-loss checks to every adapter.
The returned `InteropConformanceResult.to_dict()` payload uses the versioned
`flagquantum_interop_conformance_v1` schema. See
[Interoperability adapter development](../development/INTEROP_ADAPTERS.md) for
the required adapter layout and evidence boundary.

### Cirq circuit interoperability

Cirq is an optional static conversion boundary. Install it with
`pip install 'flagquantum[cirq]'` and convert only `cirq.Circuit` artifacts:

```python
from flagquantum.ecosystem.cirq import from_cirq, to_cirq

ir = from_cirq(cirq_circuit)
round_trip = to_cirq(ir)
```

The v1 adapter supports the gate subset in
`contracts/cirq-interop-contract.toml`, contiguous `LineQubit` indices, bound
real parameters, and an explicit statevector qubit order. Moment packing,
measurements, global phase operations, symbolic parameters, tags, classical
controls, noise, and unsupported gates fail closed with machine-readable
diagnostics. Cirq objects remain inside `flagquantum.ecosystem.cirq` and never
enter the compiler or runtime.

To execute a supported FlagQuantum circuit explicitly on local Cirq Simulator,
use the same result expressions as native execution:

```python
import flagquantum as fq
from flagquantum.ecosystem.cirq import run

circuit = fq.Circuit(2).h(0).cx(0, 1)
options = fq.ExecutionOptions(shots=1_000, seed=7)
state = run(circuit)
counts = run(circuit, outputs=fq.counts(), options=options)
```

This explicit bridge returns a FlagQuantum `ExecutionResult`; it does not alter
the default `fq.run` route. See
[Explicit Cirq Simulator execution](../guides/CIRQ_SIMULATOR_EXECUTION.md) for
its support boundary and provenance contract.

### CUDA-Q kernel export

CUDA-Q is an optional, Linux-only heterogeneous toolchain. Install it with
`pip install 'flagquantum[cudaq]'`, then export a bound static-unitary program:

```python
from flagquantum.ecosystem.cudaq import export_cudaq, to_cudaq

kernel = to_cudaq(circuit)
result = export_cudaq(circuit)
assert result.report.lossless
```

The v1 boundary is deliberately one-way and does not execute the kernel.
Reverse conversion, symbolic or non-finite parameters, measurements, noise,
control flow, kernel arguments, unsupported gates, and lossy export fail closed
with machine-readable diagnostics. CUDA-Q objects remain inside
`flagquantum.ecosystem.cudaq`. Statevector conformance explicitly reverses bit
axes because CUDA-Q wire zero is least-significant while FlagQuantum qubit zero
is most-significant.

### Qiskit IR interoperability

Qiskit is an optional control-plane adapter, not a FlagQuantum runtime
dependency. Install it with `pip install 'flagquantum[qiskit]'`, then convert at
the versioned IR boundary:

```python
from flagquantum.ecosystem.qiskit import from_qiskit, to_qiskit

ir = from_qiskit(qiskit_circuit)
round_trip = to_qiskit(ir)
```

These Qiskit-specific functions and result types implement the common adapter
protocol rather than defining a parallel framework architecture. They remain
experimental and have their own tested dependency-version window.

Both directions fail closed when an operation, control-flow construct, or
parameter expression cannot be represented losslessly. Qiskit arithmetic
parameter expressions are imported after symbolic simplification when they use
only addition, multiplication, numeric constants, and negation; subtraction and
division by a numeric constant are represented through that subset. Functions,
powers, division by a parameter, and other symbolic operations are rejected.
Use `import_qiskit()`
or `export_qiskit()` to receive the converted object together with a
machine-readable `QiskitConversionReport`. `allow_lossy=True` must be explicit
and records every skipped operation; it is intended for inspection, not silent
execution fallback. Importing `flagquantum` or `flagquantum.ecosystem.qiskit`
does not import Qiskit.

Custom unitary matrices on one to three qubits are supported in both
directions. The adapter reverses the local input and output bit axes because
Qiskit treats the first qarg as the least-significant local bit while
FlagQuantum treats the first instruction qubit as the most-significant local
bit. Shape, finite-value, unitarity, and width checks fail closed with
machine-readable issue codes before a matrix crosses the adapter boundary.

The supported bidirectional gate set, parameter names, bit-index mapping,
statevector endianness, loss policy, unsupported boundary, and certified
Qiskit/Aer version lanes are pinned in `contracts/qiskit-interop-contract.toml`. Run the
same deterministic semantic certification used by CI when qualifying a new
environment:

```python
from flagquantum.ecosystem.qiskit import run_qiskit_conformance

result = run_qiskit_conformance()
assert result.passed
```

The implementation is partitioned under `flagquantum.runtime.dynamic` into
`circuit`, `result`, `execution`, `routing`, `deployment`, and `dialects`
boundaries. Existing `fq.experimental` names and the
`flagquantum.runtime.dynamic` import path remain compatible.

The stable surface also includes circuit and IR construction, backend
compilation, runtime planning, and deployment helpers. The generated table is
authoritative for exact names.

## Stability boundaries

- `fq.experimental` has no compatibility guarantee.
- Compatibility imports are migration aids and are not implied stable.
- A planner result describes intent and estimates; it is never runtime or
  benchmark evidence.
- Operator/backend support comes from the executable lowering registry in the
  [generated capability table](../generated/OPERATOR_CAPABILITIES.md).
- Runtime evidence must satisfy the [typed contracts](RUNTIME_CONTRACTS.md).

Examples in stable documentation are executed by documentation contract tests.
New public names must first be importable, snapshot-tested, and added to the
stable API manifest.

### Explicit measurement records to QEC events

`circuit.compile_m2d_converter(detector_map=..., observable_map=...)` prepares
reference-normalized conversion of explicit Z measurements in source order.
`DynamicCircuit` inherits this method; the existing builder is unchanged.
A `MeasurementMap` column denotes a measurement occurrence, not a classical
slot. Two measurements of the same qubit keep separate columns, and
`converter.measurement_qubits` may contain duplicates. Call
`converter.convert(measurements=records, separate_observables=True)` with a
shot-major CPU bool tensor to obtain separate owned detector and observable
flip tensors. No new sampling happens during conversion.

See the [runnable repeated-slot example](../../examples/qec/dynamic_measurement_conversion.py).
The embedded macOS arm64 profile requires no Stim Python package. Standard
builds use the optional Stim 1.16.0 SDK. The existing free
`qec.execution.measurement_conversion.compile_m2d_converter` remains the
terminal-readout entry point with its existing signature and support boundary.

## Native detector sampling and exact DEM

`Circuit.compile_detector_sampler(detector_map=..., observable_map=..., seed=...)`
uses explicit measurement instruction order, including repeated classical slots.
`sample(shots)` returns reference-normalized CPU bool detector flips; use
`separate_observables=True` for a pair, `append_observables=True` for one array,
and `bit_packed=True` for LSB-first uint8. Appended packing crosses the parity
boundary without intermediate byte padding. Zero shots do not advance RNG.
`Circuit.detector_error_model` returns the existing FlagQuantum DEM record.

Run `python -m examples.qec.native_detector_sampling` with PyMatching and either
the embedded wheel or the Stim 1.16.0 extra. This bounded three-data-qubit
code-capacity example is not a threshold study. The default source must have
explicit Z records and a default CPU PyTorch initial state. Fixed Clifford
gates, resets, single-slot X feedback and one-/two-qubit Pauli channels are
supported. T, conditional H, general noise and unsupported exact DEM analysis
refuse; there is no approximation or SV fallback. A channel may be sampleable
but not convertible to an exact independent-mechanism DEM.

The approved contract is [QEC native detector execution](../development/QEC_NATIVE_DETECTOR_EXECUTION_PROPOSAL.md).
Output copies and conservatively padded tables are individually bounded at
64 MiB, exact-analysis support at one million cells and DEM text at 16 MiB.
These are allocation/work guards, not an RSS or performance claim. Compiled
sampling reuses lowered source and RNG, not frame scratch. No detector file
writer, MemoryCircuit backend replacement, new builder, SDK source integration
for PyMatching, or broad parity certification is implied.

## Convert a measurement file to detector and logical files

Next-release additive API:
`CompiledMeasurementsToDetectionEventsConverter.convert_file(...)`. Create the
existing handle with `circuit.compile_m2d_converter(...)` for explicit records
or the existing terminal converter factory. Existing `.convert()` is unchanged.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import flagquantum as fq
from flagquantum.dynamic import DynamicCircuit
from flagquantum.qec.execution.context import MeasurementMap

source = (DynamicCircuit(1).measure(0, classical_bit=0)
          .measure(0, classical_bit=0).conditional("x", 0, classical_bit=0)
          .measure(0, classical_bit=0))
converter = fq.Circuit.from_ir(source.to_ir()).compile_m2d_converter(
    detector_map=MeasurementMap(3, ((0, 1), (0, 2))),
    observable_map=MeasurementMap(3, ((1,),)),
)
with TemporaryDirectory() as directory:
    root = Path(directory)
    source_path, events, logical = root / "input.b8", root / "events.b8", root / "logical.b8"
    source_path.write_bytes(bytes([2]) * 64)  # External fault records: 010.
    converter.convert_file(
        measurements_filepath=source_path, measurements_format="b8",
        detection_events_filepath=events, detection_events_format="b8",
        obs_out_filepath=logical, obs_out_format="b8",
    )
    assert events.read_bytes() == logical.read_bytes() == bytes([1]) * 64
```

Inputs: `01`, `b8`, `r8`, `ptb64`, `hits`, `dets` (M occurrence indices).
Outputs: `01`, `b8`, `r8`, `hits`, `dets` (typed D/L indices).
`append_observables=True` may be combined with a separate `obs_out_filepath`.
A selected PTB64 output or non-None sweep path is refused before I/O. All format
arguments are validated, including unused formats. Empty input publishes empty
files without numerical conversion. Paths accept strings and path-like objects.
See [bounds and failure behavior](../development/QEC_MEASUREMENT_FILE_CONVERSION_PROPOSAL.md).

## Captured shot-file reading candidate

`flagquantum.qec.execution.shot_data` owns the two record-reading entry points.
`read_shot_data_file` returns owned CPU Torch tensors in stored M/D/L order;
`iter_shot_data_file` validates an immutable snapshot before yielding batches and
requires the embedded profile. Use `contextlib.closing` on partial consumption.
Six encodings are supported; independently pack separated logical columns.
Inputs are bounded at 1 GiB and principal payload at 64 MiB, excluding runtime
RSS and caller-retained batches. Zero stored columns are refused. See
[the approved proposal](../development/QEC_SHOT_DATA_READING_PROPOSAL.md) for
exact budgets, API mapping and remaining parity gaps. Native and installed
acceptance are pending for this candidate.

## Write caller-owned shot data candidate

`write_shot_data_file(*, data, path, format, num_measurements=None,
num_detectors=None, num_observables=None)` writes CPU `torch.bool` rows or
little-endian bit-packed CPU `torch.uint8` rows in `01`, `b8`, `r8`, `ptb64`,
`hits`, or `dets`. Specify measurement columns alone, or detector and observable
columns; measurements cannot be combined with D/L columns. Nonzero packed
padding and incomplete PTB64 groups are refused. Existing files and symlinks are
never replaced. The candidate limits principal payload to 64 MiB and estimated
output to 1 GiB; neither is a process RSS bound. SDK mode uses Stim 1.16.0;
embedded mode calls the locked native writer and fails closed if unavailable.
Installed acceptance is pending. See the
[approved proposal](../development/QEC_SHOT_DATA_WRITING_PROPOSAL.md).

## Reusable independent DEM sampling

`model.compile_sampler(seed=7)` returns a CPU `CompiledDemSampler` from
`flagquantum.qec.execution.dem_sampling`. `sample(shots, bit_packed=True,
return_errors=True)` returns detector, observable and error tables. Error column
`i` follows canonical `model.errors[i]`, including repeated signatures; it does
not follow the insertion order of constructor arguments. Replay accepts bool or
packed uint8 independently of output packing and ignores unused input padding.
Returned padding is zero and arrays own storage.

`sample_write` streams optional detector, observable and error outputs in `01`,
`b8`, `r8`, `ptb64`, `hits` or `dets`. Error files use M labels, detector files D
and observable files L. PTB64 requires a multiple of 64 shots. Zero shots produce
empty results without advancing RNG. Files never overwrite destinations; three
outputs publish sequentially, with owned-inode rollback on failure rather than
cross-file atomic visibility. Replay is validated on a bounded immutable snapshot.

The 64 MiB principal-data guard includes all native tables, result and replay
copies; it is not process RSS or model/parser heap. Each dimension is at most
65,536, targets at most 262,144, canonical text at most 1 MiB, aggregate final
outputs at most 1 GiB, and replay snapshots separately at most 1 GiB. Native
stripes have at most 1024 shots. Handles belong to the creating thread/process,
cannot be serialized, and invalidate after execution/publication failure.
Validation failures preserve the handle. No backend fallback is performed.

Every stated `error_id` is refused before preparation, preserving the existing
independence boundary. Use unchanged `dem_sampling()` for exclusive groups.
Seed reproducibility requires the same backend/build/SIMD and call partition;
SDK/native/platform byte equality is not promised for random draws. Exact replay
and deterministic mechanisms are the cross-implementation witnesses.

Run `python -m examples.qec.compiled_dem_sampler` with the existing PyMatching
extra and a Stim 1.16.0 SDK or embedded build. Expected output is
`shots 64 batches 4 logical_failures 0`. macOS arm64 offline wheel/sdist
builds and installed native acceptance passed, including an environment without
the Stim Python package. See the implementation acceptance record in
`docs/development/QEC_COMPILED_DEM_SAMPLING_PROPOSAL.md`. This bounded
capability makes no performance, threshold, full-parity or scalability claim.

## Bosonic DQME-SQ evolution

For one bath, pass the system Hamiltonian, coupling operator and bath directly.

```python
import flagquantum as fq

d = fq.dynamics
system = d.OpenQuantumSystem(
    hamiltonian=fq.X(0),
    coupling=fq.Z(0),
    bath=d.BosonicBath(eta=[0.1], gamma=[1.0]),
)
result = fq.run(
    system, solver=d.DQME(max_tier=3),
    initial_state="0", times=[0., .01, .02],
    outputs=fq.expectation(fq.Z(0)),
)
print(result.expectation())
```

`result.plan` holds the same plan as an explicit call to `fq.plan`.
Use `DQME(integrator="krylov-exponential", solve_tolerance=1e-10, max_tier=3)`
to configure a direct solve. The default is Runge-Kutta. For multiple
independent baths use interactions and optionally inspect the plan before running.

```python
import flagquantum as fq

system = fq.dynamics.OpenQuantumSystem(
    hamiltonian=fq.X(0),
    interactions=[
        fq.dynamics.Interaction(operator=fq.Z(0), bath=fq.dynamics.DrudeLorentzBath(
            reorganization_energy=0.16, cutoff=0.8, temperature=0.6).decompose("matsubara", order=2)),
        fq.dynamics.Interaction(operator=fq.X(0), bath=fq.dynamics.BosonicBath([0.1], [1.0])),
    ],
)
solver = fq.dynamics.DQME(max_tier=3)
plan = fq.plan(system, solver=solver, initial_state="0", times=[0., .01, .02],
               outputs=fq.expectation(fq.Z(0), name="spin"))
result = fq.run(plan)
print(result.expectation("spin"))
```

The in-process `fq.dynamics.DQMEPlan` fixes all execution inputs. Supply
`method`, `solve_tolerance` and `options` when planning. A
`fq.dynamics.DQMEResult` contains physical density matrices, probabilities,
named expectations and diagnostics. Use `fq.dynamics.decompose(bath, "pade", order=4)`
or the equivalent method on the bath. See the [differentiable CPU example](../../examples/simulation/dqme_spin_boson.py)
and [convergence guide](../../flagquantum/simulation/dynamics/dqme/README.md).

Each interaction represents an independent environment. The tier is shared
across all modes. Choose the expansion per bath before planning. Legacy programs constructed as DQME with hamiltonian, coupling and
bath still accept a string solver in fq.plan.

To run the same system as projected native circuits, set
`path="circuit"` on the DQME solver and select `"statevector"`, `"density_matrix"`, `"mps"` or
`"tensor_network"` through `fq.ExecutionOptions(method=...)`. A circuit
uses one symmetric product step per output interval. See the
[backend comparison](../../examples/simulation/dqme_circuit.py).
The optional result fields `pauli_terms`, `log_success_probabilities` and
`success_probabilities` describe the projected circuit path. Direct runs
retain `maximum_relative_defect`, which is absent for product formulas.

With circuit `density_matrix`, `final_encoded_density_matrix` holds the
conditional register after removing the ancilla. Only this mode accepts
`noise_model` for gate channels. With noise, `density_matrices` and observables
are trace-reference estimates that can violate Hermiticity or positivity.
Inspect `diagnostics()` before interpreting them. Readout rules are refused.

### Ordered registers in open systems

`registers=[spin, atom]` defines the tensor order spin ⊗ atom. The first
site is most significant. Run the [order example](../../examples/simulation/dqme_registers.py)
to see both orders and their identical local predictions.

```python
import flagquantum as fq

d = fq.dynamics
spin = fq.Register(1, name="spin")
atom = fq.Register(1, dim=3, name="atom")
system = d.OpenQuantumSystem(
    registers=[spin, atom],
    hamiltonian=fq.X(spin) + 0.3 * fq.Sz(atom) + 0.1 * fq.Z(spin) * fq.Sx(atom),
    coupling=fq.Sz(atom),
    bath=d.BosonicBath([0.16 - 0.08j], [1.0]),
)
print(system)
result = fq.run(system, solver=d.DQME(max_tier=2),
                initial_state={spin: 0, atom: 2}, times=[0., .01, .02])
print(result.expectation(fq.Sz(atom)))
print(result.reduced_density_matrix(atom).shape)
```

The order is visible in `system.summary()` and `result.plan.to_dict()["tensor_order"]`.
For registered systems, a tuple gives one level per site in that order.
A dictionary can use register objects, unique names or indexed elements.
Every site must be assigned exactly once. A register of size two takes two
levels, for example `{pair: (0, 1)}`. Use a tensor for arbitrary amplitudes,
density matrices and batches. Raw tensors follow declaration order.

Pauli X, Y, Z require a two-level site. Sx, Sy, Sz use spin (dim−1)/2 in
descending magnetic order. A one-site register may stand for its only element.
For larger registers select an element such as `pair[0]`. A register belongs
to the system by identity. Creating a second object with the same name is an error
when it is used as an operand of the first system.

After evolution, `result.expectation(operator)` uses stored matrices.
`result.reduced_density_matrix([atom, spin])` keeps sites in the requested
order, retaining time and optional batch axes. `result.marginal_probabilities(atom)`
returns the real diagonal. `result.probabilities` still gives full populations.
Mixed dimensions require direct evolution. All-qubit registered models also
support the existing projected circuit path.
